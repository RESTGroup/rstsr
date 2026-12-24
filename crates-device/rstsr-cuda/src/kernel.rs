//! Kernel compilation, caching, and launch.
//!
//! Sources are generated CUDA C; compilation goes through NVRTC, to CUBIN
//! for a native `sm_` target (the default) or to PTX for a `compute_`
//! target. Compiled functions are cached per ordinal in memory and on disk.
//! `FlatLaunch` is the flat one-element-per-thread launcher for
//! elementwise/copy/gather/sequence kernels; other kernel classes
//! (reductions, GEMM, scans) get their own geometry. Marshaling is plain
//! bytes, so no cudarc dtype trait is on our path.
//!
//! # Loading a kernel from another crate
//!
//! [`make_key`] and [`CudaOrdinalObj::kernel_function`] are the public entry
//! points for crates that take this crate as a dependency. Get the ordinal
//! object from [`crate::device::DeviceCuda::ordinal_obj`], build a key, then
//! load the function; the per-ordinal memory cache, the resolved target, and
//! the disk cache are shared with this crate's own kernels.
#![cfg_attr(
    rstsr_hip,
    doc = r##"```no_run
use rstsr_hip::cudarc::driver::CudaFunction;
use rstsr_hip::device::DeviceCuda;
use rstsr_hip::kernel;

# fn main() {
let dev = DeviceCuda::new(0);
let src = r#"extern "C" __global__ void ext_k(float* p) { p[0] = 1.0f; }"#;
let key = kernel::make_key(dev.ordinal_obj(), "ext_k", src, &[]).unwrap();
let _target = key.arch.as_str();
let function: std::sync::Arc<CudaFunction> = dev.ordinal_obj().kernel_function(&key).unwrap();
let _ = function;
# }
```"##
)]
#![cfg_attr(
    not(rstsr_hip),
    doc = r##"```no_run
use rstsr_cuda::cudarc::driver::CudaFunction;
use rstsr_cuda::device::DeviceCuda;
use rstsr_cuda::kernel;

# fn main() {
let dev = DeviceCuda::new(0);
let src = r#"extern "C" __global__ void ext_k(float* p) { p[0] = 1.0f; }"#;
let key = kernel::make_key(dev.ordinal_obj(), "ext_k", src, &[]).unwrap();
let _target = key.arch.as_str();
let function: std::sync::Arc<CudaFunction> = dev.ordinal_obj().kernel_function(&key).unwrap();
let _ = function;
# }
```"##
)]
//!
//! The source must define `void <name>(...)`; the process-wide target and
//! cache settings apply to every crate in the process:
//! `RSTSR_CUDA_ARCH` under `rstsr-cuda`, `RSTSR_HIP_ARCH` under `rstsr-hip`.

use crate::buffer::CudaBuffer;
use crate::error::{map_driver_error, map_driver_result};
use crate::registry::CudaOrdinalObj;
use crate::stream::CudaStreamObj;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use rstsr_core::prelude_dev::*;

#[cfg(not(rstsr_hip))]
use cudarc::driver::sys::CUresult;
use cudarc::driver::sys::{CUevent, CUevent_flags, CUevent_wait_flags};
use cudarc::driver::{result as dr, CudaFunction, CudaStream};
use cudarc::nvrtc::{CompileOptions, Ptx};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

mod compile;

/// Shared CUDA C prelude: fixed-width names, complex pairs, IEEE helpers.
pub(crate) const CUDA_PRELUDE: &str = r#"
typedef signed char rstsr_i8; typedef short rstsr_i16; typedef int rstsr_i32;
typedef long long rstsr_i64; typedef long long rstsr_isz;
typedef unsigned char rstsr_u8; typedef unsigned short rstsr_u16; typedef unsigned int rstsr_u32;
typedef unsigned long long rstsr_u64; typedef unsigned long long rstsr_usz;
// One template serves both complex widths; the aliases keep the CNAME
// strings (and cache keys) stable. Layout {re, im} is byte-identical to
// the previous plain structs.
template <typename T>
struct rstsr_complex {
    T re, im;
    __device__ rstsr_complex() {}
    __device__ rstsr_complex(T r, T i) : re(r), im(i) {}
};
template <typename T>
__device__ rstsr_complex<T> rstsr_make_complex(T re, T im) { return rstsr_complex<T>(re, im); }
using rstsr_c32 = rstsr_complex<float>;
using rstsr_c64 = rstsr_complex<double>;
// Squared magnitude: the L2 fold's element op, overloaded by the complex header.
__device__ float rstsr_abs2(float x) { return x * x; }
__device__ double rstsr_abs2(double x) { return x * x; }
// Squared magnitude in the accumulator's own type: the pair fold's second slot.
__device__ float rstsr_cabs2(float x) { return x * x; }
__device__ double rstsr_cabs2(double x) { return x * x; }
// Real part: a bypass for a real value, `.re` for a complex one.
__device__ double rstsr_re(double x) { return x; }
__device__ float rstsr_re(float x) { return x; }
// Divide by the contracted count in the value's own type: `mean`'s post-step, both kinds.
__device__ float rstsr_cdiv_count(float a, rstsr_usz n) { return a / (float)n; }
__device__ double rstsr_cdiv_count(double a, rstsr_usz n) { return a / (double)n; }
"#;

/// Bump when generated-source semantics or the disk payload change.
/// The warp-sync mask type: CUDA takes a 32-bit mask; HIP's RDNA shuffles
/// demand a 64-bit one (`sizeof(MaskT) == 8` static assert; the runtime
/// trims it for wave32).
#[cfg(not(rstsr_hip))]
pub(crate) const WARP_MASK_DEF: &str = "typedef unsigned int RSTSR_WARP_MASK_T;\n#define RSTSR_WARP_MASK 0xffffffffu\n";
#[cfg(rstsr_hip)]
pub(crate) const WARP_MASK_DEF: &str =
    "typedef unsigned long long RSTSR_WARP_MASK_T;\n#define RSTSR_WARP_MASK 0xffffffffffffffffull\n";

/// DTK hipRTC compatibility shims that must follow the toolkit headers.
pub(crate) const DTK_COMPAT_SHIM: &str = r#"
#ifdef RSTSR_DTK_WARP_SYNC_COMPAT
// DTK hipRTC omits the preview sync builtins; use the wave intrinsics directly.
#define __shfl_sync(mask, var, lane) __shfl((var), (lane))
#define __shfl_down_sync(mask, var, delta) __shfl_down((var), (delta))
#define __shfl_up_sync(mask, var, delta) __shfl_up((var), (delta))
#define __activemask() RSTSR_WARP_MASK
// DTK hipRTC miscompiles narrow integer division even through explicit casts;
// this non-inlined wide helper keeps the promoted computation.
__device__ __noinline__ long long rstsr_div_promote(long long x, long long y) { return x / y; }
#endif
"#;

/// Platform include section shared by all kernel assemblers: warp mask, toolkit
/// headers, DTK compatibility shims, then the complex header that consumes them.
pub(crate) fn include_section(includes: &[&str]) -> String {
    let mut s = String::from(WARP_MASK_DEF);
    let (mut toolkit_includes, mut complex_includes): (Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new());
    for include in includes {
        if include.contains("@RSTSR_COMPLEX_HEADER@") {
            complex_includes.push(*include);
        } else {
            toolkit_includes.push(*include);
        }
    }
    s.push_str(&crate::kernels::splice_includes(&toolkit_includes));
    s.push_str(DTK_COMPAT_SHIM);
    s.push_str(&crate::kernels::splice_includes(&complex_includes));
    s
}

const FORMAT_VERSION: u32 = 6;

/// Math helpers shared by elementwise kernels: NumPy-parity remainder
/// (CPU `ExtReal::ext_rem` semantics) and shift-square integer pow
/// (CPU `ExtNum::ext_pow` for ints; the device op rejects negative
/// exponents before the launch).
pub(crate) const MATH_HELPER: &str = r#"
// NVRTC provides the isnan/isinf/signbit/copysign overloads implicitly
// (cuda_fp16.h-style device intrinsics); no host math headers are on the
// include path, so NaN is a bit-pattern constant (Rust's canonical quiet
// NaN, matching the CPU devices).
__device__ float rstsr_nanf() { return __int_as_float(0x7fc00000); }

// Either-operand NaN propagation and the zero tie-break of the CPU
// ext_max/ext_min (and NumPy): the second operand is returned when the
// values compare equal, which fixes the sign of a 0.0/-0.0 tie. The plain
// select chain (no PTX max.NaN, which needs sm_80 and canonicalizes the
// payload) keeps NaN payloads and runs on every arch.
__device__ double rstsr_maxnand(double x, double y) {
    return (isnan(x) ? x : (isnan(y) ? y : (x > y ? x : y)));
}
__device__ double rstsr_minnand(double x, double y) {
    return (isnan(x) ? x : (isnan(y) ? y : (x < y ? x : y)));
}
__device__ float rstsr_maxnanf(float x, float y) {
    return (isnan(x) ? x : (isnan(y) ? y : (x > y ? x : y)));
}
__device__ float rstsr_minnanf(float x, float y) {
    return (isnan(x) ? x : (isnan(y) ? y : (x < y ? x : y)));
}
__device__ double rstsr_nan() { return __longlong_as_double(0x7ff8000000000000LL); }

__device__ float rstsr_fremf(float x, float y) {
    // CPU ExtReal::ext_rem: NaN propagation, inf-dividend NaN, inf-divisor
    // sign rule, divisor-signed zero on exact multiples, else fmod
    // adjusted toward the divisor's sign.
    if (isnan(x) || isnan(y)) return rstsr_nanf();
    if (isinf(x)) return rstsr_nanf();
    if (isinf(y)) {
        if (x == 0.0f) return copysignf(0.0f, y);
        return (signbit(x) == signbit(y)) ? x : y;
    }
    if (y == 0.0f) return rstsr_nanf();
    float r = fmodf(x, y);
    if (r == 0.0f) return copysignf(0.0f, y);
    if (signbit(r) != signbit(y)) r += y;
    return r;
}

__device__ double rstsr_frem(double x, double y) {
    if (isnan(x) || isnan(y)) return rstsr_nan();
    if (isinf(x)) return rstsr_nan();
    if (isinf(y)) {
        if (x == 0.0) return copysign(0.0, y);
        return (signbit(x) == signbit(y)) ? x : y;
    }
    if (y == 0.0) return rstsr_nan();
    double r = fmod(x, y);
    if (r == 0.0) return copysign(0.0, y);
    if (signbit(r) != signbit(y)) r += y;
    return r;
}

__device__ long long rstsr_ipow(long long base, long long exp_in) {
    // Exponent width follows the CPU ext_pow (`other as u32`); the device
    // op rejects negative exponents on the host. Unsigned accumulation
    // makes the wrapping multiplication well defined (Rust release-mode
    // wrap; the store truncates to the output width).
    unsigned int exp = (unsigned int)exp_in;
    unsigned long long b = (unsigned long long)base;
    unsigned long long result = 1ULL;
    while (exp > 0) {
        if (exp & 1U) result *= b;
        b *= b;
        exp >>= 1;
    }
    return (long long)result;
}
"#;

/// Cache key of one compiled kernel specialization.
///
/// Construct with [`make_key`]; the fields are public for inspection. Do not
/// build one by hand: `make_key` resolves the target and fixes the option
/// order that the in-memory cache and the disk hash agree on.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct KernelKey {
    /// Kernel entry-point name.
    pub name: String,
    /// Full generated source (prelude + kernel).
    pub source: String,
    /// Resolved target; set by [`make_key`].
    pub arch: KernelArch,
    /// NVRTC options including the library defaults; set by [`make_key`].
    pub options: String,
}

impl KernelKey {
    fn disk_hash(&self) -> u64 {
        self.disk_hash_with(compile::nvrtc_version(), abi_namespace())
    }

    /// Version seam: production hashes the process RTC version and the ABI
    /// namespace; tests inject both to prove they participate.
    fn disk_hash_with(&self, nvrtc: &str, abi: &str) -> u64 {
        let mut h = DefaultHasher::new();
        FORMAT_VERSION.hash(&mut h);
        abi.hash(&mut h);
        nvrtc.hash(&mut h);
        self.source.hash(&mut h);
        self.arch.hash(&mut h);
        self.options.hash(&mut h);
        h.finish()
    }
}

#[cfg(not(rstsr_hip))]
fn abi_namespace() -> &'static str {
    ""
}

#[cfg(rstsr_hip)]
fn abi_namespace() -> &'static str {
    crate::hiprc::ABI_NODE
}

/// One cached compilation result: PTX text or CUBIN bytes (CUDA), or one
/// binary HSACO code object (HIP — hipRTC emits ELF only).
enum KernelImage {
    #[cfg_attr(rstsr_hip, allow(dead_code))] // never constructed on HIP
    Ptx(String),
    Cubin(Vec<u8>),
}

impl KernelImage {
    fn into_module_image(self) -> Ptx {
        match self {
            #[cfg(not(rstsr_hip))]
            Self::Ptx(src) => Ptx::from_src(src),
            #[cfg(rstsr_hip)]
            Self::Ptx(_) => unreachable!("hipRTC emits binary code objects only"),
            Self::Cubin(bytes) => Ptx::from_binary(bytes),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(not(rstsr_hip))]
            Self::Ptx(src) => src.as_bytes(),
            #[cfg(rstsr_hip)]
            Self::Ptx(_) => unreachable!("hipRTC emits binary code objects only"),
            Self::Cubin(bytes) => bytes,
        }
    }
}

/// One process-wide resolution of the RTC include path.
struct RtcIncludeState {
    dirs: Vec<String>,
    searched: Vec<String>,
    hipcc_attempted: bool,
}

fn push_include_candidate(candidates: &mut Vec<PathBuf>, path: PathBuf) {
    if !candidates.contains(&path) {
        candidates.push(path);
    }
}

/// RTC search path for the headers our dtype includes need (`cuda_fp16.h` /
/// `cuda_bf16.h` on CUDA, `hip/hip_fp16.h` / `hip/hip_bf16.h` on HIP; the RTC
/// front ends have no builtin copy). Resolved once: the paths enter the cache
/// key, so the lookup must also be cheap.
fn nvrtc_include_dirs() -> &'static [String] {
    &rtc_include_state().dirs
}

fn rtc_include_state() -> &'static RtcIncludeState {
    static STATE: OnceLock<RtcIncludeState> = OnceLock::new();
    STATE.get_or_init(|| {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = std::env::var_os(crate::backend::env_name("INCLUDE")) {
            push_include_candidate(&mut candidates, PathBuf::from(p));
        }
        #[cfg(not(rstsr_hip))]
        for key in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"] {
            if let Some(p) = std::env::var_os(key) {
                push_include_candidate(&mut candidates, PathBuf::from(p).join("include"));
            }
        }
        #[cfg(rstsr_hip)]
        {
            let family = crate::hiprc::ABI_FAMILY;
            let root_var = if family == "dtk" { "HIPRC_DTK_ROOT" } else { "HIPRC_ROCM_ROOT" };
            if let Some(p) = std::env::var_os(root_var) {
                push_include_candidate(&mut candidates, PathBuf::from(p).join("include"));
            }
            if let Some(root) = crate::hiprc::DETECTED_ROOT {
                push_include_candidate(&mut candidates, PathBuf::from(root).join("include"));
            }
            for key in ["HIP_PATH", "ROCM_PATH"] {
                if let Some(p) = std::env::var_os(key) {
                    push_include_candidate(&mut candidates, PathBuf::from(p).join("include"));
                }
            }
            let default = if family == "dtk" { "/opt/dtk/include" } else { "/opt/rocm/include" };
            push_include_candidate(&mut candidates, PathBuf::from(default));
        }
        #[cfg(not(rstsr_hip))]
        push_include_candidate(&mut candidates, PathBuf::from("/usr/local/cuda/include"));
        push_include_candidate(&mut candidates, PathBuf::from("/usr/include"));

        let searched = candidates.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        let search_dirs: Vec<PathBuf> =
            candidates.into_iter().filter(|d| probe_header(d).is_some_and(|p| p.is_file())).collect();
        #[cfg(rstsr_hip)]
        let (dirs, hipcc_attempted) = if search_dirs.is_empty() {
            let found =
                hipcc_include_dirs().into_iter().filter(|d| probe_header(d).is_some_and(|p| p.is_file())).collect();
            (found, true)
        } else {
            (search_dirs, false)
        };
        #[cfg(not(rstsr_hip))]
        let (dirs, hipcc_attempted) = (search_dirs, false);
        RtcIncludeState {
            dirs: dirs.into_iter().map(|d| d.to_string_lossy().into_owned()).collect(),
            searched,
            hipcc_attempted,
        }
    })
}

/// The header the dtype includes need, under this backend.
#[cfg(not(rstsr_hip))]
fn probe_header(d: &Path) -> Option<PathBuf> {
    Some(d.join("cuda_fp16.h"))
}

#[cfg(rstsr_hip)]
fn probe_header(d: &Path) -> Option<PathBuf> {
    Some(d.join("hip").join("hip_fp16.h"))
}

#[cfg(rstsr_hip)]
fn parse_hipcc_include_dirs(stderr: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut in_list = false;
    for line in stderr.lines() {
        let line = line.trim();
        if line.contains("#include <...> search starts here:") {
            in_list = true;
        } else if in_list {
            if line == "End of search list." {
                break;
            }
            if !line.is_empty() {
                dirs.push(PathBuf::from(line));
            }
        }
    }
    dirs
}

#[cfg(rstsr_hip)]
fn hipcc_include_dirs() -> Vec<PathBuf> {
    let output = match std::process::Command::new("hipcc").args(["-x", "hip", "-E", "-v", "/dev/null"]).output() {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };
    parse_hipcc_include_dirs(&String::from_utf8_lossy(&output.stderr))
}

#[cfg(not(rstsr_hip))]
fn rtc_header_names() -> &'static [&'static str] {
    &["cuda_fp16.h", "cuda_bf16.h"]
}

#[cfg(rstsr_hip)]
fn rtc_header_names() -> &'static [&'static str] {
    &["hip/hip_fp16.h", "hip/hip_bf16.h"]
}

/// Diagnose a missing dtype header from the already-resolved include state.
fn header_missing_hint(source: &str) -> Option<String> {
    let state = rtc_include_state();
    let missing: Vec<&str> = rtc_header_names()
        .iter()
        .copied()
        .filter(|h| source.contains(&format!("#include <{h}>")))
        .filter(|h| !state.dirs.iter().any(|d| Path::new(d).join(h).is_file()))
        .collect();
    if missing.is_empty() {
        return None;
    }
    let searched = if state.dirs.is_empty() { &state.searched } else { &state.dirs };
    let fallback = if state.hipcc_attempted {
        "; a last-resort `hipcc -x hip -E -v /dev/null` include query also found no matching header"
    } else {
        ""
    };
    Some(format!(
        "missing RTC header {}; set {} to the toolkit include directory or source the toolkit environment; searched: {}{}",
        missing.iter().map(|h| format!("`{h}`")).collect::<Vec<_>>().join(", "),
        crate::backend::env_name("INCLUDE"),
        searched.join(", "),
        fallback,
    ))
}

/// `RSTSR_CUDA_STRICT_FP=1`: forbid FMA contraction (`-fmad=true` is NVRTC's **default**).
///
/// The default is what makes `l2_norm`/`var`/`vecdot` differ from the CPU in the last bits: the
/// CPU computes `fl(x*x)` and then `fl(a + that)`, a contracted kernel computes `fma(x, x, a)`, and
/// one rounding is not two. That is a legitimate speed/parity trade — FMA is free throughput on
/// every NVIDIA part — but it should be a decision the caller can reverse rather than a property
/// discovered by comparing results.
///
/// Note what this cannot fix: the reduction *tree* still adds in a different order than a
/// sequential loop, and transcendentals are a different implementation (`sinf` is NVIDIA's, not
/// Rust's). This knob removes exactly one of the three differences — see the crate docs.
fn strict_fp() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| matches!(std::env::var(crate::backend::env_name("STRICT_FP")).as_deref(), Ok("1") | Ok("true")))
}

/// Effective compile options from the resolved inputs: every include path,
/// the FMA policy and the caller's extras all travel through the cache key.
/// `arch` enters separately on CUDA and in the HIP option list.
#[cfg(rstsr_hip)]
fn compile_options_with(extra: &[&str], includes: &[String], strict: bool) -> Vec<String> {
    let mut opts: Vec<String> = vec!["-std=c++17".into()];
    opts.extend(includes.iter().map(|d| format!("-I{d}")));
    opts.extend(extra.iter().map(|s| s.to_string()));
    #[cfg(rstsr_hip)]
    if crate::hiprc::ABI_FAMILY == "dtk" {
        opts.push("-DRSTSR_DTK_WARP_SYNC_COMPAT".into());
    }
    opts.push(if strict { "-ffp-contract=off".into() } else { "-ffp-contract=fast".into() });
    opts
}

#[cfg(not(rstsr_hip))]
fn compile_options_with(extra: &[&str], includes: &[String], strict: bool) -> Vec<String> {
    let mut opts: Vec<String> = vec!["--std=c++17".into()];
    opts.extend(includes.iter().map(|d| format!("--include-path={d}")));
    opts.extend(extra.iter().map(|s| s.to_string()));
    if strict {
        opts.push("--fmad=false".into());
    }
    #[cfg(debug_assertions)]
    opts.push("-lineinfo".into());
    opts
}

/// Library-fixed compile options for this process. `arch` enters separately.
fn compile_options(extra: &[&str]) -> Vec<String> {
    compile_options_with(extra, nvrtc_include_dirs(), strict_fp())
}

/// HIP: the structured hipRTC options built from the key's option list. Every
/// effective input is already in `options`; no unkeyed structured field may
/// add an include path or an FMA policy.
#[cfg(rstsr_hip)]
fn hip_compile_options(options: Vec<String>, arch: &str) -> CompileOptions {
    CompileOptions {
        options: options.into_iter().chain([format!("--offload-arch={arch}")]).collect(),
        ..Default::default()
    }
}

/// One `RSTSR_CUDA_ARCH` request, before the device resolves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArchRequest {
    Auto,
    Cubin,
    Ptx,
    Sm(u32),
    Compute(u32),
    /// HIP: one exact `gfx<N>` code-object target.
    #[cfg(rstsr_hip)]
    Gfx(u32),
}

/// A resolved target: the NVRTC arch and the artifact it produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelArch {
    /// CUBIN for `sm_<n>`.
    Cubin(u32),
    /// PTX for `compute_<n>` (never constructed on HIP).
    #[cfg_attr(rstsr_hip, allow(dead_code))]
    Ptx(u32),
    /// HIP: a native `gfx<n>` code object (hipRTC emits ELF only).
    #[cfg(rstsr_hip)]
    Gfx(u32),
}

impl KernelArch {
    /// The RTC target spelling: `sm_<n>`, `compute_<n>`, or `gfx<n>`.
    pub fn as_str(self) -> String {
        match self {
            Self::Cubin(n) => format!("sm_{n}"),
            Self::Ptx(n) => format!("compute_{n}"),
            #[cfg(rstsr_hip)]
            Self::Gfx(n) => format!("gfx{n}"),
        }
    }

    // only the CUDA policy paths read it back (the HIP notice compares bools)
    #[cfg_attr(rstsr_hip, allow(dead_code))]
    fn number(self) -> u32 {
        match self {
            Self::Cubin(n) | Self::Ptx(n) => n,
            #[cfg(rstsr_hip)]
            Self::Gfx(n) => n,
        }
    }

    fn artifact_extension(self) -> &'static str {
        match self {
            Self::Cubin(_) => "cubin",
            Self::Ptx(_) => "ptx",
            #[cfg(rstsr_hip)]
            Self::Gfx(_) => "hsaco",
        }
    }
}

impl core::fmt::Display for KernelArch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.as_str())
    }
}

/// Unset uses the native CUBIN; `RSTSR_CUDA_ARCH` overrides it.
const DEFAULT_REQUEST: ArchRequest = ArchRequest::Auto;

/// `RSTSR_CUDA_ARCH`: one process-wide target/format selector.
///
/// Read before anything is compiled, so it is a `OnceLock`: a process
/// compiles for one target. An unparsable value warns once and falls back to
/// `auto`; an empty value is `auto` without noise.
fn arch_override() -> ArchRequest {
    static OV: OnceLock<ArchRequest> = OnceLock::new();
    *OV.get_or_init(|| {
        let Ok(raw) = std::env::var(crate::backend::env_name("ARCH")) else {
            return DEFAULT_REQUEST;
        };
        match parse_arch_override(&raw) {
            Some(a) => a,
            None => {
                eprintln!(
                    "rstsr-{}: ignoring {}={raw:?}; expected {}; using auto",
                    crate::backend::BACKEND_LOWER,
                    crate::backend::env_name("ARCH"),
                    expected_arch_spellings()
                );
                DEFAULT_REQUEST
            },
        }
    })
}

/// `""`/`auto` -> `Auto`, `sm_80` -> `Sm(80)`, etc.
///
/// Split out from the env read so the rule is testable: the read happens once
/// per process, the validation should not be untested because of that.
fn parse_arch_override(raw: &str) -> Option<ArchRequest> {
    if raw.trim().is_empty() {
        return Some(ArchRequest::Auto);
    }
    match raw {
        "auto" => Some(ArchRequest::Auto),
        "cubin" => Some(ArchRequest::Cubin),
        "ptx" => Some(ArchRequest::Ptx),
        _ => {
            #[cfg(rstsr_hip)]
            if let Some(digits) = raw.strip_prefix("gfx") {
                return arch_digits(digits).map(ArchRequest::Gfx);
            }
            if let Some(digits) = raw.strip_prefix("sm_") {
                return arch_digits(digits).map(ArchRequest::Sm);
            }
            if let Some(digits) = raw.strip_prefix("compute_") {
                return arch_digits(digits).map(ArchRequest::Compute);
            }
            None
        },
    }
}

/// The accepted `ARCH` spellings, for the warning on an unparsable value.
fn expected_arch_spellings() -> &'static str {
    #[cfg(rstsr_hip)]
    {
        "auto, cubin, or gfx<N>"
    }
    #[cfg(not(rstsr_hip))]
    {
        "auto, cubin, ptx, sm_XY, or compute_XY"
    }
}

fn arch_digits(digits: &str) -> Option<u32> {
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Empty query results are an error; `None` means the query itself failed.
#[cfg_attr(rstsr_hip, allow(dead_code))]
fn non_empty(archs: Option<&[u32]>) -> core::result::Result<Option<&[u32]>, String> {
    match archs {
        Some([]) => Err("NVRTC reports no supported architectures".to_string()),
        other => Ok(other),
    }
}

#[cfg_attr(rstsr_hip, allow(dead_code))]
fn arch_bounds(archs: &[u32]) -> (u32, u32) {
    let min = *archs.iter().min().expect("non-empty");
    let max = *archs.iter().max().expect("non-empty");
    (min, max)
}

/// Resolve `auto` without touching the driver.
///
/// The exact native arch is CUBIN when NVRTC supports it. If the device is
/// newer than NVRTC, cap to NVRTC's highest arch and use PTX; if the device is
/// older than every supported arch, no safe target exists.
#[cfg(not(rstsr_hip))]
fn auto_target(device: u32, supported: Option<&[u32]>) -> core::result::Result<KernelArch, String> {
    let Some(archs) = non_empty(supported)? else {
        return Ok(KernelArch::Cubin(device));
    };
    if archs.contains(&device) {
        return Ok(KernelArch::Cubin(device));
    }
    let (min, max) = arch_bounds(archs);
    if device > max {
        return Ok(KernelArch::Ptx(max));
    }
    if let Some(best) = archs.iter().copied().filter(|&a| a <= device).max() {
        return Ok(KernelArch::Ptx(best));
    }
    Err(format!("device compute_{device} is older than every arch supported by NVRTC (sm_{min}..sm_{max})"))
}

#[cfg(not(rstsr_hip))]
fn cubin_target(device: u32, supported: Option<&[u32]>) -> core::result::Result<KernelArch, String> {
    if let Some(archs) = non_empty(supported)? {
        if !archs.contains(&device) {
            let (_, max) = arch_bounds(archs);
            return Err(format!("NVRTC does not support sm_{device} (highest supported sm_{max}); use auto or ptx"));
        }
    }
    Ok(KernelArch::Cubin(device))
}

/// The hostability verdict of an explicit override: the requested number on
/// CUDA (the notice re-derives the verdict), the override-matches-native
/// boolean on HIP.
#[cfg(not(rstsr_hip))]
type HostabilityCheck = u32;
#[cfg(rstsr_hip)]
type HostabilityCheck = bool;

/// Map one `RSTSR_CUDA_ARCH` request to a target; the policy is pure and
/// testable. [HIP] the resolution happens in `arch_target` instead (one
/// native gfx target), so the whole CUDA policy stays out of the HIP build.
#[cfg(not(rstsr_hip))]
fn resolve_arch(
    request: ArchRequest,
    device: u32,
    supported: Option<&[u32]>,
) -> core::result::Result<KernelArch, String> {
    match request {
        ArchRequest::Auto => auto_target(device, supported),
        ArchRequest::Cubin => cubin_target(device, supported),
        ArchRequest::Ptx => Ok(KernelArch::Ptx(device)),
        ArchRequest::Sm(n) => Ok(KernelArch::Cubin(n)),
        ArchRequest::Compute(n) => Ok(KernelArch::Ptx(n)),
    }
}

fn log_enabled() -> bool {
    static LOG: OnceLock<bool> = OnceLock::new();
    *LOG.get_or_init(|| matches!(std::env::var(crate::backend::env_name("LOG")).as_deref(), Ok("1") | Ok("true")))
}

fn cache_dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(crate::backend::env_name("CACHE")) {
        if v == "off" {
            return None;
        }
    }
    if let Some(d) = std::env::var_os(crate::backend::env_name("CACHE_DIR")) {
        return Some(PathBuf::from(d));
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(base.join("rstsr").join(crate::backend::CACHE_SUBDIR))
}

/// Per-ordinal compiled-kernel cache. Lives in `CudaOrdinalObj`'s
/// `OnceLock` slot; `pub(crate)` for the field type only.
#[derive(Default)]
pub(crate) struct KernelCachePublic {
    pub(crate) entries: Mutex<HashMap<KernelKey, Arc<CudaFunction>>>,
}
type KernelCache = KernelCachePublic;

/// Per-ordinal intern map of the *planned* elementwise functions, keyed by
/// the specialization discriminator (entry + includes + substitutions).
/// Lives on the ordinal object so it shares the kernel cache's lifetime
/// (no process-global pinning of a retired context's modules).
#[derive(Default)]
pub(crate) struct PlannedCache {
    pub(crate) entries: Mutex<HashMap<String, Arc<CudaFunction>>>,
}

impl CudaOrdinalObj {
    fn kernel_cache(&self) -> &KernelCache {
        self.kernel_cache_slot.get_or_init(KernelCache::default)
    }

    pub(crate) fn planned_cache(&self) -> &PlannedCache {
        self.planned_cache_slot.get_or_init(PlannedCache::default)
    }

    /// Compile (or fetch) the function for `key` on this ordinal.
    ///
    /// The function is cached in memory per ordinal and on disk. Concurrent
    /// cold loads may compile the same key twice; the cache write is atomic,
    /// so later loads see one entry. The returned handle is shared through an
    /// `Arc`.
    ///
    /// # Errors
    ///
    /// The target cannot be resolved, NVRTC compilation fails, or the driver
    /// rejects or cannot load the module.
    pub fn kernel_function(&self, key: &KernelKey) -> Result<Arc<CudaFunction>> {
        if let Some(f) = {
            let cache = self.kernel_cache();
            let entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.get(key).cloned()
        } {
            return Ok(f);
        }
        let image = self.load_or_compile_image(key)?;
        // HIP has no PTX JIT, so there is no PTX-version refusal to name: a
        // load failure is a wrong-arch code object or a corrupt cache, and
        // the driver's own message carries it.
        #[cfg(not(rstsr_hip))]
        let module = self.context().load_module(image.into_module_image()).map_err(|e| {
            if e.0 == CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION {
                self.unsupported_ptx_error(key)
            } else {
                map_driver_error(e)
            }
        })?;
        #[cfg(rstsr_hip)]
        let module = self.context().load_module(image.into_module_image()).map_err(map_driver_error)?;
        let function = Arc::new(module.load_function(&key.name).map_err(map_driver_error)?);
        let cache = self.kernel_cache();
        let mut entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
        // prefer a racing thread's entry over ours
        Ok(entries.entry(key.clone()).or_insert(function).clone())
    }

    /// The driver refused a PTX image; for an `auto` cap, name both limits.
    #[cfg(not(rstsr_hip))]
    fn unsupported_ptx_error(&self, key: &KernelKey) -> Error {
        let raw = std::env::var(crate::backend::env_name("ARCH")).unwrap_or_else(|_| "<unset>".to_string());
        let capped = match self.device_number().ok() {
            Some(d) if matches!(arch_override(), ArchRequest::Auto) && key.arch.number() != d => {
                Some((key.arch.number(), d))
            },
            _ => None,
        };
        rstsr_error!(DeviceError, "{}", unsupported_ptx_message(&key.name, key.arch, &raw, capped))
    }

    /// Disk-cache lookup (CUBIN or PTX), else NVRTC compile; stores on miss.
    fn load_or_compile_image(&self, key: &KernelKey) -> Result<KernelImage> {
        let hash = key.disk_hash();
        let extension = key.arch.artifact_extension();
        if let Some(dir) = cache_dir() {
            let path = dir.join(format!("k_{hash:016x}.{extension}"));
            if let Some(image) = read_cached_image(&path, extension) {
                return Ok(image);
            }
            let image = self.compile_now(key)?;
            let _ = std::fs::create_dir_all(&dir);
            let tmp = dir.join(format!(".k_{hash:016x}.tmp{}", std::process::id()));
            if std::fs::write(&tmp, image.as_bytes()).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
            return Ok(image);
        }
        self.compile_now(key)
    }

    fn compile_now(&self, key: &KernelKey) -> Result<KernelImage> {
        let options: Vec<String> = key.options.split('\u{1}').map(|s| s.to_string()).collect();
        let arch = key.arch.as_str();
        let header_hint = header_missing_hint(&key.source).map(|hint| format!("; {hint}")).unwrap_or_default();
        #[cfg(not(rstsr_hip))]
        {
            if matches!(key.arch, KernelArch::Cubin(_)) {
                let cubin = compile::compile_cubin(&key.source, &arch, &options).map_err(|e| {
                    rstsr_error!(
                        DeviceError,
                        "NVRTC CUBIN compile failed for kernel `{}` ({}): {e}{header_hint}",
                        key.name,
                        arch
                    )
                })?;
                return Ok(KernelImage::Cubin(cubin));
            }
            let arch = arch_static(&arch);
            let opts = CompileOptions { arch: Some(arch), options, ..Default::default() };
            let ptx = cudarc::nvrtc::compile_ptx_with_opts(&key.source, opts).map_err(|e| {
                rstsr_error!(DeviceError, "NVRTC compile failed for kernel `{}`: {e:?}{header_hint}", key.name)
            })?;
            Ok(KernelImage::Ptx(ptx.to_src()))
        }
        // [HIP] hipRTC: one structured-options path; the target arch rides in
        // `options` (`--offload-arch=gfx…`), so hipRTC never detects the
        // *current* device and a non-default ordinal gets its own arch.
        #[cfg(rstsr_hip)]
        {
            let opts = hip_compile_options(options, &arch);
            let code = cudarc::nvrtc::compile_ptx_with_opts(&key.source, opts).map_err(|e| {
                rstsr_error!(DeviceError, "hipRTC compile failed for kernel `{}`: {e}{header_hint}", key.name)
            })?;
            let bytes = match code {
                Ptx::Bytes(bytes) => bytes,
                _ => return Err(rstsr_error!(DeviceError, "hipRTC returned a non-binary code object")),
            };
            Ok(KernelImage::Cubin(bytes))
        }
    }

    /// Resolved target of this ordinal; `auto` is cached after the first
    /// driver query.
    pub(crate) fn arch_target(&self) -> Result<KernelArch> {
        // One choke point: the resolved target becomes the NVRTC flag, part of the key, and part of
        // the disk-cache hash, so overriding it here cannot leave the three out of step.
        let request = arch_override();
        let (target, hostability_check) = match request {
            #[cfg(not(rstsr_hip))]
            ArchRequest::Auto => {
                let cached = self.arch_slot.get_or_init(|| self.resolve_auto_target());
                let target = match cached {
                    Ok(t) => *t,
                    Err(e) => return Err(rstsr_error!(DeviceError, "arch query failed: {e}")),
                };
                (target, None)
            },
            // [HIP] hipRTC emits a native code object only; `cubin` is its alias
            #[cfg(rstsr_hip)]
            ArchRequest::Auto | ArchRequest::Cubin => {
                let cached = self.arch_slot.get_or_init(|| self.resolve_auto_target());
                let target = match cached {
                    Ok(t) => *t,
                    Err(e) => return Err(rstsr_error!(DeviceError, "arch query failed: {e}")),
                };
                (target, None)
            },
            #[cfg(not(rstsr_hip))]
            ArchRequest::Cubin => {
                let device = self.device_number()?;
                let target = resolve_arch(request, device, compile::supported_archs())
                    .map_err(|e| rstsr_error!(DeviceError, "{}={}: {e}", crate::backend::env_name("ARCH"), "cubin"))?;
                (target, None)
            },
            #[cfg(rstsr_hip)]
            ArchRequest::Gfx(n) => {
                let native = self.gfx_arch_number()?;
                (KernelArch::Gfx(n), Some(n == native))
            },
            #[cfg(not(rstsr_hip))]
            request => {
                let device = self.device_number()?;
                let target = resolve_arch(request, device, compile::supported_archs())
                    .map_err(|e| rstsr_error!(DeviceError, "{e}"))?;
                let hostability_check = match request {
                    ArchRequest::Sm(n) | ArchRequest::Compute(n) => Some(n),
                    _ => None,
                };
                (target, hostability_check)
            },
            #[cfg(rstsr_hip)]
            request => return Err(rstsr_error!(
                DeviceError,
                "{}={request:?} has no HIP meaning: hipRTC emits a native gfx code object only (no PTX JIT, no cross-arch fallback); use auto, cubin, or gfx<N>",
                crate::backend::env_name("ARCH")
            )),
        };
        self.note_arch(target, hostability_check);
        Ok(target)
    }

    /// The numeric `gfx` arch of this ordinal (e.g. `gfx1201` -> 1201), from
    /// the device properties' `gcnArchName` (feature suffixes like
    /// `:xnack-` stripped, as hipRTC spells targets).
    #[cfg(rstsr_hip)]
    pub(crate) fn gfx_arch_number(&self) -> Result<u32> {
        use std::ffi::CStr;
        let props = hiprc::hip::result::device::get_properties(self.ordinal() as i32).map_err(map_driver_error)?;
        // SAFETY: `gcnArchName` is a NUL-terminated device-property array
        let name = unsafe { CStr::from_ptr(props.gcnArchName.as_ptr()) }.to_string_lossy();
        let base = name.split(':').next().unwrap_or(&name);
        let digits = base
            .strip_prefix("gfx")
            .ok_or_else(|| rstsr_error!(DeviceError, "device arch {base:?} is not a gfx name"))?;
        digits.parse::<u32>().map_err(|_| rstsr_error!(DeviceError, "device arch {base:?} has no numeric gfx number"))
    }

    #[cfg(not(rstsr_hip))]
    fn device_number(&self) -> Result<u32> {
        let (major, minor) = self.compute_capability_f()?;
        Ok((major as u32) * 10 + (minor as u32))
    }

    #[cfg(not(rstsr_hip))]
    fn resolve_auto_target(&self) -> Result<KernelArch> {
        let device = self.device_number()?;
        let target = auto_target(device, compile::supported_archs()).map_err(|e| rstsr_error!(DeviceError, "{e}"))?;
        if let KernelArch::Ptx(n) = target {
            eprintln!(
                "rstsr-{}: NVRTC cannot target native sm_{device}; compiling compute_{n} PTX instead",
                crate::backend::BACKEND_LOWER
            );
        }
        Ok(target)
    }

    /// HIP: the native gfx target: hipRTC emits that code object, and there
    /// is no supported-arch query to consult.
    #[cfg(rstsr_hip)]
    fn resolve_auto_target(&self) -> Result<KernelArch> {
        Ok(KernelArch::Gfx(self.gfx_arch_number()?))
    }

    fn note_arch(&self, target: KernelArch, hostability_check: Option<HostabilityCheck>) {
        self.arch_notice_slot.get_or_init(|| {
            #[cfg(not(rstsr_hip))]
            if let Some(n) = hostability_check {
                debug_assert_eq!(target.number(), n);
                if let Ok((major, minor)) = self.compute_capability_f() {
                    let hostable = match target {
                        KernelArch::Cubin(n) => n / 10 == major as u32 && n % 10 <= minor as u32,
                        KernelArch::Ptx(n) => n <= (major as u32) * 10 + (minor as u32),
                    };
                    if !hostable {
                        eprintln!(
                            "rstsr-{}: compiling {target} on compute_{major}{minor}; it is a \
                             cross-compile target and will not load on this device",
                            crate::backend::BACKEND_LOWER
                        );
                    }
                }
            }
            // [HIP] `hostability_check` is the override-matches-native verdict
            #[cfg(rstsr_hip)]
            if let Some(hostable) = hostability_check {
                if !hostable {
                    let native =
                        self.gfx_arch_number().map(|n| format!("gfx{n}")).unwrap_or_else(|_| "<unknown>".into());
                    eprintln!(
                        "rstsr-{}: compiling {target} on native {native}; it is a cross-compile \
                         target and will not load on this device",
                        crate::backend::BACKEND_LOWER
                    );
                }
            }
            if !log_enabled() {
                return;
            }
            let raw = std::env::var(crate::backend::env_name("ARCH")).unwrap_or_else(|_| "<unset>".to_string());
            let device = self
                .compute_capability_f()
                .map(|(major, minor)| format!("{major}.{minor}"))
                .unwrap_or_else(|_| "<unknown>".to_string());
            let name = self.context().name().unwrap_or_else(|_| "<unknown>".to_string());
            let cache = cache_dir().map(|p| p.display().to_string()).unwrap_or_else(|| "<off>".to_string());
            let artifact = target.artifact_extension();
            eprintln!(
                "rstsr-{}: kernel target: ordinal={} device={name:?} cc={device} raw={raw:?} \
                 target={target} artifact={artifact} cache={cache} nvrtc={}",
                crate::backend::BACKEND_LOWER,
                self.ordinal(),
                compile::nvrtc_version()
            );
        });
    }
}

/// The load-failure message; `capped` is `(nvrtc, device)` when `auto` had
/// to fall back to PTX on a newer device.
#[cfg(not(rstsr_hip))]
fn unsupported_ptx_message(name: &str, arch: KernelArch, raw: &str, capped: Option<(u32, u32)>) -> String {
    if let Some((n, d)) = capped {
        return format!(
            "the CUDA driver cannot load PTX for kernel `{name}` (target `{arch}`): NVRTC cannot \
             target this device natively (it supports at most `compute_{n}`, not `sm_{d}`), and \
             this driver is older than the PTX ISA NVRTC emits. No generated-kernel target is \
             available; install a driver that supports the toolkit's PTX ISA, or a toolkit whose \
             NVRTC supports sm_{d} (RSTSR_CUDA_ARCH={raw:?})."
        );
    }
    format!(
        "the CUDA driver cannot load PTX for kernel `{name}` (target `{arch}`): the toolkit's PTX ISA \
         is newer than this driver supports. Use RSTSR_CUDA_ARCH=cubin (or unset) for a native \
         CUBIN (RSTSR_CUDA_ARCH={raw:?})."
    )
}

fn read_cached_image(path: &Path, extension: &str) -> Option<KernelImage> {
    // every HIP artifact is an ELF code object (`hsaco`); CUDA carries `cubin`
    if cfg!(rstsr_hip) || extension == "cubin" {
        let bytes = std::fs::read(path).ok()?;
        if bytes.starts_with(b"\x7fELF") {
            Some(KernelImage::Cubin(bytes))
        } else {
            None
        }
    } else {
        Some(KernelImage::Ptx(std::fs::read_to_string(path).ok()?))
    }
}

/// Build a [`KernelKey`] for `name` compiled from `source` on `ordinal`.
///
/// `source` must define `void name(...)`; `extra` is appended to the
/// library's NVRTC options. The target is resolved once per ordinal from
/// `RSTSR_CUDA_ARCH` and recorded in the key, so the key, the NVRTC flag and
/// the disk-cache hash cannot disagree. This does not compile; pass the key
/// to [`CudaOrdinalObj::kernel_function`] to load it.
///
/// Callers with static source pass a cached assembled string (see
/// `kernels_ops::*_assembled`); dtype-specialized callers build it per call.
///
/// [`CudaOrdinalObj::kernel_function`]: crate::registry::CudaOrdinalObj::kernel_function
pub fn make_key(ordinal: &CudaOrdinalObj, name: &str, source: &str, extra: &[&str]) -> Result<KernelKey> {
    // `name` is the symbol `kernel_function` will look up in the module, so it has to appear in the
    // source as a definition. Checked here because the alternative is discovering the mismatch as
    // `CUDA_ERROR_NOT_FOUND, "named symbol not found"` on hardware, which names neither the kernel
    // nor the caller: it cost a GPU round trip when the scan kernel was registered as `cumsum`
    // instead of `rstsr_cumsum`. The source is right here, so the check is local and permanent
    // rather than a `debug_assert!` that release builds skip.
    //
    // This is also the answer to "is the cache-key namespace complete?" for the *name* half: a key
    // can no longer disagree with the entry it will load.
    match source.find(&format!("void {name}(")) {
        Some(_) => {},
        None => rstsr_raise!(
            DeviceError,
            "kernel `{name}` is not defined as `void {name}(...)` in the source it was keyed with; \
             the launch would fail with `named symbol not found`"
        )?,
    }
    let arch = ordinal.arch_target()?;
    let options = compile_options(extra).join("\u{1}");
    Ok(KernelKey { name: name.to_string(), source: source.to_string(), arch, options })
}

/// Intern one `&'static str` per distinct arch (the safe NVRTC layer
/// takes `&'static str`; the set is bounded by the visible devices).
#[cfg_attr(rstsr_hip, allow(dead_code))]
fn arch_static(arch: &str) -> &'static str {
    static ARCHES: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let mut guard = ARCHES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = guard.get(arch) {
        return s;
    }
    let leaked: &'static str = Box::leak(arch.to_string().into_boxed_str());
    guard.insert(arch.to_string(), leaked);
    leaked
}

/// Shared launch geometry: 256 threads per block (one element per thread for
/// the flat launchers; compaction strides these threads over a chunk of
/// `ceil(n / grid)` entries). 256 divides every SM's thread capacity evenly
/// and is supported by all CUDA GPUs; per-arch tuning is deferred to the
/// future vectorized/multi-element kernels.
pub(crate) const BLOCK: u32 = 256;

/// Grid width for a one-element-per-thread flat launch, with the `u32` guard
/// [`FlatLaunch`] does not apply itself. Callers return before guards/scratch
/// when `n == 0`; this helper is for the nonempty launches only.
pub(crate) fn checked_grid(n: usize) -> Result<u32> {
    let grid = n.div_ceil(BLOCK as usize);
    if grid > u32::MAX as usize {
        return rstsr_raise!(
            UnImplemented,
            "{}: flat launch grid {grid} exceeds u32::MAX",
            crate::backend::BACKEND_LOWER
        );
    }
    Ok(grid as u32)
}

/// Flat 1-D launcher: one element per thread, `ceil(n / BLOCK)`
/// blocks, no shared memory; owns the param storage for one launch.
/// Elementwise/gather/sequence kernels use this; other kernel classes
/// (reductions, GEMM, scans) get their own launch geometry.
/// Explicit grid/block dims for a launch (tiled 2-D kernels).
pub(crate) type LaunchShape = ((u32, u32, u32), (u32, u32, u32));

pub(crate) struct FlatLaunch<'a> {
    stream: &'a Arc<CudaStreamObj>,
    function: &'a CudaFunction,
    n: usize,
    elems_per_thread: u32,
    /// Explicit `(grid, block)` overrides for non-1-D geometries (tiled
    /// kernels); when set, `n`/`elems_per_thread` are ignored.
    explicit_shape: Option<LaunchShape>,
    params: Vec<Vec<u8>>,
    /// Read-event guards of every buffer argument; dropped after the launch,
    /// so each read event covers the consuming kernel and the allocation
    /// stream's free waits for it (foreign-stream read lifetime).
    reads: Vec<cudarc::driver::SyncOnDrop<'a>>,
}

impl<'a> FlatLaunch<'a> {
    pub fn new(stream: &'a Arc<CudaStreamObj>, function: &'a CudaFunction, n: usize) -> Self {
        Self {
            stream,
            function,
            n,
            elems_per_thread: 1,
            explicit_shape: None,
            params: Vec::with_capacity(8),
            reads: Vec::new(),
        }
    }

    /// Grid covers `elems_per_thread` consecutive elements per thread
    /// (flat ILP entries); `n` stays the launch element count.
    pub fn elems_per_thread(mut self, ept: u32) -> Self {
        self.elems_per_thread = ept;
        self
    }

    /// Launch with an explicit grid/block shape (tiled 2-D kernels).
    pub fn explicit_shape(mut self, grid: (u32, u32, u32), block: (u32, u32, u32)) -> Self {
        self.explicit_shape = Some((grid, block));
        self
    }

    /// Push a raw byte scalar (fixed-size `Pod`-like value).
    pub fn arg_bytes(mut self, bytes: &[u8]) -> Self {
        self.params.push(bytes.to_vec());
        self
    }

    pub fn arg_u64(self, v: u64) -> Self {
        self.arg_bytes(&v.to_ne_bytes())
    }

    pub fn arg_usize(self, v: usize) -> Self {
        self.arg_u64(v as u64)
    }

    /// Push a 32-bit `int`/`unsigned` kernel parameter (exact width).
    pub fn arg_i32(self, v: i32) -> Self {
        self.arg_bytes(&v.to_ne_bytes())
    }

    /// Base device pointer of `buf` (null for empty buffers). The read
    /// event is recorded after [`Self::launch`] enqueues the kernel, so the
    /// buffer's allocation stream waits for this launch before its free.
    pub fn arg_buf<'b, T>(mut self, buf: &'b CudaBuffer<T>) -> Self
    where
        'b: 'a,
    {
        if buf.is_empty() {
            return self.arg_u64(0);
        }
        let (ptr, guard) = buf.read_ptr_on(self.stream);
        self.reads.push(guard);
        self.arg_u64(ptr as u64)
    }

    /// `arg_buf` folded with an element-unit offset (the common planned-kernel
    /// pointer form).
    pub fn arg_ptr<'b, T>(self, buf: &'b CudaBuffer<T>, offset_elems: usize) -> Self
    where
        'b: 'a,
    {
        if buf.is_empty() {
            return self.arg_u64(0);
        }
        let (ptr, guard) = buf.read_ptr_on(self.stream);
        let mut this = self;
        this.reads.push(guard);
        this.arg_u64((ptr as u64).wrapping_add(offset_elems as u64 * core::mem::size_of::<T>() as u64))
    }

    /// `arg_ptr` for an optional buffer operand (null when absent).
    pub fn arg_ptr_opt<'b, T>(self, buf: Option<&'b CudaBuffer<T>>, offset_elems: usize) -> Self
    where
        'b: 'a,
    {
        match buf {
            Some(buf) => self.arg_ptr(buf, offset_elems),
            None => self.arg_u64(0),
        }
    }

    /// Enqueue the kernel (async; host sync happens only at host reads).
    pub fn launch(mut self) -> Result<()> {
        let (grid, block): LaunchShape = if let Some(sh) = self.explicit_shape {
            sh
        } else {
            let work = (BLOCK as usize) * self.elems_per_thread as usize;
            ((self.n.div_ceil(work) as u32, 1, 1), (BLOCK, 1, 1))
        };
        if grid.0 == 0 {
            return Ok(());
        }
        let mut ptrs: Vec<*mut core::ffi::c_void> =
            self.params.iter_mut().map(|p| p.as_mut_ptr() as *mut core::ffi::c_void).collect();
        // SAFETY: live function/stream handles; params outlive the enqueue;
        // same-context launch (kernels are looked up through this ordinal).
        unsafe {
            self.stream.inner().context().bind_to_thread().map_err(map_driver_error)?;
            map_driver_result(dr::launch_kernel(
                self.function.cu_function(),
                grid,
                block,
                0,
                self.stream.inner().cu_stream(),
                &mut ptrs,
            ))?;
        }
        // the enqueued kernel is covered by every read event from here on
        drop(self.reads);
        Ok(())
    }
}

/// Event wrapper for cross-stream ordering.
pub(crate) struct Event(CUevent);

impl Event {
    pub fn create() -> Result<Self> {
        // no host-side synchronize on this event, so BLOCKING_SYNC is not
        // needed; DISABLE_TIMING alone is a valid enum variant
        let e = dr::event::create(CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(map_driver_error)?;
        Ok(Self(e))
    }

    /// Record on `stream`, then make `wait_stream` wait for it.
    ///
    /// # Safety
    /// Both streams must belong to the same context.
    pub unsafe fn order(
        &self,
        stream: cudarc::driver::sys::CUstream,
        wait_stream: cudarc::driver::sys::CUstream,
    ) -> Result<()> {
        map_driver_result(dr::event::record(self.0, stream))?;
        map_driver_result(dr::stream::wait_event(wait_stream, self.0, CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT))
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // a leaked event is harmless; destruction failure unrecoverable
        unsafe { dr::event::destroy(self.0).ok() };
    }
}

/// Order `buf`'s allocation stream before execution on `exec` (no-op when
/// they match). Returns the event guard; drop after the launch is enqueued.
pub(crate) fn order_input<T>(buf: &CudaBuffer<T>, exec: &Arc<CudaStreamObj>) -> Result<Option<Event>> {
    order_input_raw(buf, exec.inner())
}

/// `order_input` over a raw cudarc stream (for paths that only hold the
/// buffer's own stream, e.g. the memcpy fast path).
pub(crate) fn order_input_raw<T>(buf: &CudaBuffer<T>, exec: &Arc<CudaStream>) -> Result<Option<Event>> {
    let alloc_stream = buf.as_bytes().stream();
    if alloc_stream.cu_stream() == exec.cu_stream() {
        return Ok(None);
    }
    #[cfg(rstsr_hip)]
    if alloc_stream.context().ordinal() != exec.context().ordinal() {
        return Err(rstsr_error!(
            DeviceMismatch,
            "hip: cross-ordinal event ordering is not supported (streams belong to different HIP contexts)"
        ));
    }
    let event = Event::create()?;
    // SAFETY: both streams belong to this ordinal's context (buffers and
    // device values of one ordinal never mix contexts).
    unsafe { event.order(alloc_stream.cu_stream(), exec.cu_stream())? };
    Ok(Some(event))
}

/// Order execution on `exec` before later work on `buf`'s allocation stream
/// (no-op when they match), the mirror of [`order_input`]. Required after an
/// op writes into an existing buffer: host reads only synchronize that
/// buffer's allocation stream. Call it after the op is enqueued: the event
/// captures everything enqueued so far.
pub(crate) fn order_output<T>(buf: &CudaBuffer<T>, exec: &Arc<CudaStreamObj>) -> Result<Option<Event>> {
    order_output_raw(buf, exec.inner())
}

/// `order_output` over a raw cudarc stream.
pub(crate) fn order_output_raw<T>(buf: &CudaBuffer<T>, exec: &Arc<CudaStream>) -> Result<Option<Event>> {
    let alloc_stream = buf.as_bytes().stream();
    if alloc_stream.cu_stream() == exec.cu_stream() {
        return Ok(None);
    }
    #[cfg(rstsr_hip)]
    if alloc_stream.context().ordinal() != exec.context().ordinal() {
        return Err(rstsr_error!(
            DeviceMismatch,
            "hip: cross-ordinal event ordering is not supported (streams belong to different HIP contexts)"
        ));
    }
    let event = Event::create()?;
    // SAFETY: both streams belong to this ordinal's context.
    unsafe { event.order(exec.cu_stream(), alloc_stream.cu_stream())? };
    Ok(Some(event))
}

/// The shared T0 index-decomposition fragments (rank-generic), part of
/// every kernel source.
///
/// `rstsr_index_to_offset` decomposes `lin` by one operand's shape in
/// row-major order (elementwise kernels: both operands share the output's
/// logical shape, strides 0 = broadcast axis).
/// `rstsr_iter_offset` decomposes `lin` by an operand's *own* shape in the
/// device's order; assign kernels use it for each side separately, which
/// also covers rank/shape-changing assigns (positional zip in iteration
/// order, matching the CPU devices).
const INDEX_HELPER: &str = r#"
__device__ rstsr_usz rstsr_index_to_offset(rstsr_usz lin, int rank,
    const rstsr_usz* oshape, const rstsr_usz* strides, rstsr_usz base_offset) {
    rstsr_usz off = base_offset;
    for (int ax = rank - 1; ax >= 0; --ax) {
        off += (lin % oshape[ax]) * strides[ax];
        lin /= oshape[ax];
    }
    return off;
}

__device__ rstsr_usz rstsr_iter_offset(rstsr_usz lin, int rank,
    const rstsr_usz* shape, const rstsr_usz* strides, rstsr_usz base_offset,
    int col_major) {
    rstsr_usz off = base_offset;
    if (col_major) {
        for (int ax = 0; ax < rank; ++ax) {
            off += (lin % shape[ax]) * strides[ax];
            lin /= shape[ax];
        }
    } else {
        for (int ax = rank - 1; ax >= 0; --ax) {
            off += (lin % shape[ax]) * strides[ax];
            lin /= shape[ax];
        }
    }
    return off;
}
"#;

/// Build the full source: prelude + dtype includes + index/math helpers +
/// kernel body.
pub(crate) fn assemble_source(includes: &[&str], body: &str) -> String {
    let mut s = String::from(CUDA_PRELUDE);
    s.push_str(&include_section(includes));
    let _ = write!(s, "\n{INDEX_HELPER}");
    let _ = write!(s, "\n{MATH_HELPER}");
    let _ = write!(s, "\n{body}");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The env read happens once per process, so the *rule* is what gets tested.
    #[test]
    fn arch_override_parses_every_mode() {
        assert_eq!(parse_arch_override(""), Some(ArchRequest::Auto));
        assert_eq!(parse_arch_override("   "), Some(ArchRequest::Auto));
        assert_eq!(parse_arch_override("auto"), Some(ArchRequest::Auto));
        assert_eq!(parse_arch_override("cubin"), Some(ArchRequest::Cubin));
        assert_eq!(parse_arch_override("ptx"), Some(ArchRequest::Ptx));
        assert_eq!(parse_arch_override("sm_80"), Some(ArchRequest::Sm(80)));
        assert_eq!(parse_arch_override("compute_120"), Some(ArchRequest::Compute(120)));
        #[cfg(rstsr_hip)]
        assert_eq!(parse_arch_override("gfx1201"), Some(ArchRequest::Gfx(1201)));
        #[cfg(not(rstsr_hip))]
        assert_eq!(parse_arch_override("gfx1201"), None);
        // Only the documented spellings; a typo is warned about, not silently forced.
        for bad in [
            "AUTO",
            "CUBIN",
            "PTX",
            "GFX1201",
            "gfx1201 ",
            "gfx12o1",
            "sm_",
            "compute_",
            "sm_x",
            "compute_8o",
            " compute_80",
            "sm_80 ",
            "compute_-1",
            "garbage",
        ] {
            assert_eq!(parse_arch_override(bad), None, "{bad:?} should be refused");
        }
    }

    #[test]
    fn arch_numbers_compare_like_capabilities() {
        assert_eq!(KernelArch::Ptx(80).number(), 80);
        assert_eq!(KernelArch::Cubin(120).number(), 120);
        #[cfg(rstsr_hip)]
        {
            assert_eq!(KernelArch::Gfx(1201).number(), 1201);
            assert_eq!(KernelArch::Gfx(1201).as_str(), "gfx1201");
            assert_eq!(KernelArch::Gfx(1201).artifact_extension(), "hsaco");
        }
        assert!(KernelArch::Ptx(86).number() > KernelArch::Ptx(80).number());
        assert!(KernelArch::Ptx(86).number() < KernelArch::Ptx(90).number());
    }

    #[test]
    fn checked_grid_guards_u32_and_matches_flat_geometry() {
        assert_eq!(checked_grid(0).unwrap(), 0);
        assert_eq!(checked_grid(1).unwrap(), 1);
        assert_eq!(checked_grid(BLOCK as usize).unwrap(), 1);
        assert_eq!(checked_grid(BLOCK as usize + 1).unwrap(), 2);
        let err = checked_grid(usize::MAX).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "got {err}");
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn cuda_arch_override_rejects_gfx_like_the_baseline() {
        for raw in ["gfx1201", "gfx", "gfx0", "gfx1201:xnack-", "gfx12o1"] {
            assert_eq!(parse_arch_override(raw), None, "{raw:?}");
        }
        assert_eq!(parse_arch_override("sm_86"), Some(ArchRequest::Sm(86)));
        assert_eq!(parse_arch_override("compute_86"), Some(ArchRequest::Compute(86)));
        assert_eq!(parse_arch_override("ptx"), Some(ArchRequest::Ptx));
        assert_eq!(expected_arch_spellings(), "auto, cubin, ptx, sm_XY, or compute_XY");
    }

    #[test]
    #[cfg(rstsr_hip)]
    fn hip_dtk_enables_warp_sync_compat() {
        let opts = compile_options_with(&[], &[], false);
        let has_macro = opts.iter().any(|opt| opt == "-DRSTSR_DTK_WARP_SYNC_COMPAT");
        assert_eq!(has_macro, crate::hiprc::ABI_FAMILY == "dtk", "{opts:?}");
    }

    #[test]
    fn dtk_compat_shim_ordering() {
        for includes in [["#include <hip/hip_fp16.h>", "//@RSTSR_COMPLEX_HEADER@//"], [
            "//@RSTSR_COMPLEX_HEADER@//",
            "#include <hip/hip_fp16.h>",
        ]] {
            let src = assemble_source(&includes, "int x;");
            let include = src.find("#include <hip/hip_fp16.h>").expect("include present");
            let shim = src.find("#ifdef RSTSR_DTK_WARP_SYNC_COMPAT").expect("shim present");
            let complex = src.find("rstsr_cshfl_down").expect("complex header present");
            assert!(include < shim, "DTK shim must follow toolkit headers:\n{src}");
            assert!(shim < complex, "DTK shim must precede the complex header:\n{src}");
            assert!(src.contains("__shfl_sync"), "sync shim present");
        }
    }

    #[test]
    #[cfg(rstsr_hip)]
    fn hip_options_key_strict_fp_and_include_paths() {
        let includes = vec!["/opt/rocm/include".to_string()];
        let fast = compile_options_with(&[], &includes, false);
        let strict = compile_options_with(&[], &includes, true);
        assert!(fast.iter().any(|opt| opt == "-ffp-contract=fast"), "{fast:?}");
        assert!(strict.iter().any(|opt| opt == "-ffp-contract=off"), "{strict:?}");
        assert!(!fast.iter().any(|opt| opt == "-ffp-contract=off"), "{fast:?}");
        assert!(!strict.iter().any(|opt| opt == "-ffp-contract=fast"), "{strict:?}");
        assert_ne!(fast, strict);
        for opts in [&fast, &strict] {
            assert!(opts.iter().any(|opt| opt == "-I/opt/rocm/include"), "{opts:?}");
        }
        let other_include = compile_options_with(&[], &["/other/include".to_string()], false);
        assert_ne!(fast, other_include);

        let key = |options: &[String]| KernelKey {
            name: "k".to_string(),
            source: "void k() {}".to_string(),
            arch: KernelArch::Gfx(1201),
            options: options.join("\u{1}"),
        };
        assert_ne!(key(&fast).disk_hash_with("1", "test"), key(&strict).disk_hash_with("1", "test"));
        assert_ne!(key(&fast).disk_hash_with("1", "test"), key(&other_include).disk_hash_with("1", "test"));
    }

    #[test]
    #[cfg(rstsr_hip)]
    fn hip_compile_options_do_not_add_unkeyed_inputs() {
        let key_options = compile_options_with(&["--extra"], &["/opt/rocm/include".to_string()], true);
        let opts = hip_compile_options(key_options.clone(), "gfx1201");
        let expected = key_options.iter().cloned().chain(["--offload-arch=gfx1201".to_string()]).collect::<Vec<_>>();
        assert_eq!(opts, CompileOptions { options: expected, ..Default::default() });
        assert!(opts.fmad.is_none());
        assert!(opts.include_paths.is_empty());
        assert!(opts.ftz.is_none());
        assert!(opts.use_fast_math.is_none());
        assert!(opts.arch.is_none());
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn cuda_options_keep_fmad_and_include_semantics() {
        let includes = vec!["/usr/local/cuda/include".to_string()];
        let fast = compile_options_with(&[], &includes, false);
        let strict = compile_options_with(&[], &includes, true);
        assert!(!fast.iter().any(|o| o.starts_with("--fmad")), "{fast:?}");
        assert!(strict.iter().any(|opt| opt == "--fmad=false"), "{strict:?}");
        assert!(fast.iter().any(|opt| opt == "--include-path=/usr/local/cuda/include"), "{fast:?}");
        assert!(strict.iter().any(|opt| opt == "--std=c++17"), "{strict:?}");
        assert_eq!(fast.iter().any(|o| o == "-lineinfo"), cfg!(debug_assertions));
        assert_ne!(fast, strict);
        let other = compile_options_with(&[], &["/other/include".to_string()], false);
        assert_ne!(fast, other);
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn auto_target_prefers_native_cubin() {
        assert_eq!(auto_target(86, Some(&[70, 75, 80, 86])), Ok(KernelArch::Cubin(86)));
        assert_eq!(auto_target(86, None), Ok(KernelArch::Cubin(86)));
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn auto_target_caps_to_nvrtc_and_falls_back_to_ptx() {
        assert_eq!(auto_target(89, Some(&[70, 75, 80, 86])), Ok(KernelArch::Ptx(86)));
        assert_eq!(auto_target(82, Some(&[70, 75, 80, 86])), Ok(KernelArch::Ptx(80)));
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn auto_target_refuses_a_device_older_than_nvrtc() {
        assert!(auto_target(60, Some(&[70, 75, 80])).is_err());
        assert!(auto_target(86, Some(&[])).is_err());
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn cubin_target_requires_nvrtc_support() {
        assert_eq!(cubin_target(86, Some(&[70, 86])), Ok(KernelArch::Cubin(86)));
        assert_eq!(cubin_target(86, None), Ok(KernelArch::Cubin(86)));
        assert!(cubin_target(89, Some(&[70, 86])).is_err());
        assert!(cubin_target(86, Some(&[])).is_err());
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn aliases_resolve_to_the_same_target() {
        let supported = Some(&[70, 75, 80, 86][..]);
        assert_eq!(resolve_arch(ArchRequest::Auto, 86, supported), resolve_arch(ArchRequest::Cubin, 86, supported));
        assert_eq!(resolve_arch(ArchRequest::Auto, 86, supported), Ok(KernelArch::Cubin(86)));
        assert_eq!(
            resolve_arch(ArchRequest::Ptx, 86, supported),
            resolve_arch(ArchRequest::Compute(86), 86, supported)
        );
        assert_eq!(resolve_arch(ArchRequest::Ptx, 86, supported), Ok(KernelArch::Ptx(86)));
        assert_eq!(resolve_arch(ArchRequest::Sm(80), 86, supported), Ok(KernelArch::Cubin(80)));
        assert_eq!(resolve_arch(ArchRequest::Compute(80), 120, supported), Ok(KernelArch::Ptx(80)));
    }

    #[test]
    fn cache_key_carries_the_nvrtc_version() {
        let key = KernelKey {
            name: "k".to_string(),
            source: "void k() {}".to_string(),
            arch: KernelArch::Cubin(86),
            options: String::new(),
        };
        assert_ne!(key.disk_hash_with("12.6", "test"), key.disk_hash_with("12.8", "test"));
        assert_eq!(key.disk_hash_with("12.6", "test"), key.disk_hash_with("12.6", "test"));
        let mut other = key.clone();
        other.arch = KernelArch::Ptx(86);
        assert_ne!(key.disk_hash_with("12.6", "test"), other.disk_hash_with("12.6", "test"));
        assert_ne!(key.disk_hash_with("12.6", "rocm-07140"), key.disk_hash_with("12.6", "dtk-26040"));
    }

    #[test]
    #[cfg(rstsr_hip)]
    fn hipcc_include_list_is_parsed() {
        let stderr = "AMD clang version\n#include <...> search starts here:\n /opt/dtk/include\n /usr/include\nEnd of search list.\n";
        assert_eq!(parse_hipcc_include_dirs(stderr), vec![
            PathBuf::from("/opt/dtk/include"),
            PathBuf::from("/usr/include")
        ]);
    }

    #[test]
    #[cfg(rstsr_hip)]
    fn cache_namespace_is_the_abi_node() {
        assert_eq!(abi_namespace(), crate::hiprc::ABI_NODE);
    }

    #[test]
    #[cfg(not(rstsr_hip))]
    fn unsupported_ptx_message_names_both_limits_only_when_capped() {
        let capped = unsupported_ptx_message("k", KernelArch::Ptx(86), "auto", Some((86, 89)));
        let arch_env = crate::backend::env_name("ARCH");
        for needle in ["compute_86", "sm_89", &format!("{arch_env}=\"auto\"")] {
            assert!(capped.contains(needle), "{capped}");
        }
        let explicit = unsupported_ptx_message("k", KernelArch::Ptx(86), "ptx", None);
        let arch_env = crate::backend::env_name("ARCH");
        assert!(explicit.contains(&format!("{arch_env}=cubin")));
        assert!(explicit.contains(&format!("{arch_env}=\"ptx\"")));
        assert!(!explicit.contains("NVRTC cannot target"));
    }

    #[test]
    fn artifact_kind_and_rendering_follow_the_target() {
        assert_eq!(KernelArch::Cubin(86).artifact_extension(), "cubin");
        assert_eq!(KernelArch::Ptx(86).artifact_extension(), "ptx");
        assert_eq!(KernelArch::Cubin(86).to_string(), "sm_86");
        assert_eq!(KernelArch::Ptx(86).to_string(), "compute_86");
        #[cfg(rstsr_hip)]
        {
            assert_eq!(KernelArch::Gfx(1201).artifact_extension(), "hsaco");
            assert_eq!(KernelArch::Gfx(1201).to_string(), "gfx1201");
        }
    }
}
