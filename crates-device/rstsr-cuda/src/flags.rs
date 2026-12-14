//! Runtime flags for the CUDA device.

use crate::compute_mode::{ComputeRule, WorkspaceOom, WorkspacePolicy};
use crate::matmul::{MatMulDrivers, MatMulUseSyrk};
use rstsr_core::prelude_dev::*;
use std::sync::RwLock;

/// The default per-stream cuTENSOR workspace size (the size cuTENSOR's own documentation
/// recommends for contractions; non-GEMM `f64` contractions use 32-36 MiB of it).
pub const DEFAULT_CUTENSOR_WORKSPACE_BYTES: usize = 128 << 20;

/// Runtime flags of a CUDA device (additive; `Clone`, not `Copy`).
///
/// Two layers:
/// - a process-global default, read by [`default_flags`] and writable via [`set_default_flags`];
/// - a per-device `Option<CudaRuntimeFlags>` override: `None` tracks the global, `Some(x)` pins
///   ([`DeviceCuda::with_flags`][crate::device::DeviceCuda::with_flags]).
///
/// Flags are resolved at launch time by flag-consuming ops, but compared as
/// stored (see `DeviceCuda::same_device`). No flag is seeded from the environment: op behaviour is
/// set programmatically; only the kernel-build inputs (arch, strict-fp, include paths, cache
/// location) are environment variables, because they are part of the PTX cache key.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct CudaRuntimeFlags {
    /// Ordered per-output compute-policy fallback rules.
    ///
    /// Rules are keyed by exact output storage type ([`crate::compute_mode::OutputType`]). An
    /// output type with no matching entries uses the built-in `[ComputePolicy::Effective]`; when
    /// matching entries exist they are tried in order and exhausting the list returns an error.
    pub compute_fallback: Vec<ComputeRule>,
    /// Per-stream GEMM workspace sizing policy (default: `WorkspacePolicy::Auto { cap: 512 MiB }`).
    pub workspace_policy: WorkspacePolicy,
    /// Behaviour when our own GEMM workspace allocation fails with OOM (default:
    /// `WorkspaceOom::Fail`).
    pub workspace_oom: WorkspaceOom,
    /// Opt-in verification of fixed-point emulation: when set, fixed-point emulated matmuls wire
    /// a sentinel-initialized device mantissa-bit-count readback, synchronize the stream once per
    /// call, and fail if emulation did not run (or if a requested fixed mantissa count differs).
    pub verify_compute: bool,
    /// The matmul drivers a device may use (default: all of them).
    pub matmul_drivers: MatMulDrivers,
    /// When `a @ a.t()` runs as a symmetric rank-k update (default: [`MatMulUseSyrk::Scientific`]).
    pub matmul_use_syrk: MatMulUseSyrk,
    /// Print one line per matmul attempt: the triple, shape, rule, policy, precision, route,
    /// and verdict.
    pub trace_matmul: bool,
    /// The per-stream cuTENSOR workspace in bytes; `0` runs cuTENSOR without a workspace. Read
    /// when a stream first needs one, so later changes do not resize streams already initialized.
    pub cutensor_workspace_bytes: usize,
    /// Compute descriptor of the einsum/tensordot calls with an `f32` or `Complex<f32>` output
    /// (cuTENSOR's own switch).
    #[cfg(cutensor_bindings)]
    pub cutensor_compute_32f: crate::einsum::CutensorCompute32F,
    /// Compute descriptor of the einsum/tensordot calls with an `f64` or `Complex<f64>` output.
    #[cfg(cutensor_bindings)]
    pub cutensor_compute_64f: crate::einsum::CutensorCompute64F,
    /// Print one line per einsum/tensordot step: subscripts, family, dtype, descriptor, planning
    /// time and any retries.
    #[cfg(cutensor_bindings)]
    pub trace_einsum: bool,
    /// Opt-in check of the linalg `info` values: when set, every
    /// info-bearing linalg entry reads its info array back and raises what
    /// the CPU raises, instead of the default poison-and-continue policy
    /// (a failed matrix is NaN-filled and the failure recorded; see
    /// `linalg::poisoned`). Costs one synchronization per call for those who
    /// ask.
    pub linalg_check_info: bool,
    /// Print one stderr line per linalg driver attempt (`trsm` and the cuSOLVER drivers):
    /// routine, family, output type, rule, policy, precision, and verdict.
    pub trace_linalg: bool,
}

impl Default for CudaRuntimeFlags {
    fn default() -> Self {
        Self {
            compute_fallback: Vec::new(),
            workspace_policy: WorkspacePolicy::default(),
            workspace_oom: WorkspaceOom::Fail,
            verify_compute: false,
            matmul_drivers: MatMulDrivers::all(),
            matmul_use_syrk: MatMulUseSyrk::Scientific,
            trace_matmul: false,
            cutensor_workspace_bytes: DEFAULT_CUTENSOR_WORKSPACE_BYTES,
            #[cfg(cutensor_bindings)]
            cutensor_compute_32f: crate::einsum::CutensorCompute32F::F32,
            #[cfg(cutensor_bindings)]
            cutensor_compute_64f: crate::einsum::CutensorCompute64F::F64,
            #[cfg(cutensor_bindings)]
            trace_einsum: false,
            linalg_check_info: false,
            trace_linalg: false,
        }
    }
}

static CUDA_FLAGS_DEFAULT: RwLock<CudaRuntimeFlags> = RwLock::new(CudaRuntimeFlags {
    compute_fallback: Vec::new(),
    workspace_policy: WorkspacePolicy::default_const(),
    workspace_oom: WorkspaceOom::Fail,
    verify_compute: false,
    matmul_drivers: MatMulDrivers::all(),
    matmul_use_syrk: MatMulUseSyrk::Scientific,
    trace_matmul: false,
    cutensor_workspace_bytes: DEFAULT_CUTENSOR_WORKSPACE_BYTES,
    #[cfg(cutensor_bindings)]
    cutensor_compute_32f: crate::einsum::CutensorCompute32F::F32,
    #[cfg(cutensor_bindings)]
    cutensor_compute_64f: crate::einsum::CutensorCompute64F::F64,
    #[cfg(cutensor_bindings)]
    trace_einsum: false,
    linalg_check_info: false,
    trace_linalg: false,
});

/// Read the process-global default flags.
pub fn default_flags() -> CudaRuntimeFlags {
    CUDA_FLAGS_DEFAULT.read().unwrap().clone()
}

/// Set the process-global default flags. Affects devices whose flags are
/// `None` (resolved at launch time), not devices with pinned overrides.
pub fn set_default_flags(flags: CudaRuntimeFlags) {
    *CUDA_FLAGS_DEFAULT.write().unwrap() = flags;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-written default matches the static the flags are read from.
    #[test]
    fn default_flags_carry_the_workspace_size() {
        let flags = default_flags();
        assert!(flags.compute_fallback.is_empty());
        assert_eq!(flags.workspace_policy, WorkspacePolicy::Auto { cap: 512 << 20 });
        assert_eq!(flags.workspace_oom, WorkspaceOom::Fail);
        assert!(!flags.verify_compute);
        assert_eq!(flags.cutensor_workspace_bytes, DEFAULT_CUTENSOR_WORKSPACE_BYTES);
        assert_eq!(flags.cutensor_workspace_bytes, 128 << 20);
        assert_eq!(flags.matmul_drivers, MatMulDrivers::all());
        assert_eq!(flags.matmul_use_syrk, MatMulUseSyrk::Scientific);
        assert!(!flags.trace_matmul);
        assert!(!flags.trace_linalg);
        #[cfg(cutensor_bindings)]
        {
            assert_eq!(flags.cutensor_compute_32f, crate::einsum::CutensorCompute32F::F32);
            assert_eq!(flags.cutensor_compute_64f, crate::einsum::CutensorCompute64F::F64);
            assert!(!flags.trace_einsum);
        }
        assert_eq!(CudaRuntimeFlags::default(), flags);
    }
}
