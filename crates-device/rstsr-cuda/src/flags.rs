//! Runtime flags for the CUDA device.

use crate::matmul::{ComputeType16F, ComputeType64F, MatMulDrivers, MatMulUseSyrk};
use rstsr_core::prelude_dev::*;
use std::sync::RwLock;

/// Old path of [`ComputeType32F`], which now lives in [`crate::matmul`].
pub use crate::matmul::ComputeType32F;

/// The default per-stream cuTENSOR workspace size (the size cuTENSOR's own documentation
/// recommends for contractions; non-GEMM `f64` contractions use 32-36 MiB of it).
pub const DEFAULT_CUTENSOR_WORKSPACE_BYTES: usize = 128 << 20;

/// Runtime flags of a CUDA device (additive; keep small and `Copy`).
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
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct CudaRuntimeFlags {
    /// Compute type for 32-bit-float matmul (read by calls with an `f32` or `Complex<f32>` output,
    /// or half operands into an `f32` output).
    pub compute_type_32f: ComputeType32F,
    /// Compute type for 64-bit-float matmul (read by calls with an `f64` or `Complex<f64>` output).
    pub compute_type_64f: ComputeType64F,
    /// Compute type for 16-bit-float matmul (read by `f16`/`bf16`-output calls only).
    pub compute_type_16f: ComputeType16F,
    /// Mantissa bits of the 64-bit-float fixed-point emulation; `0` keeps the library
    /// default (the only value `cudarc` 0.19 can honour: any other is an error naming this
    /// field). Checked before dispatch when `compute_type_64f` is `EmulatedFixedPoint`, so
    /// every driver (cuBLASLt, `cublasGemmEx`, the classic handle) rejects it alike.
    pub fixedpoint_mantissa_bits: u32,
    /// The matmul drivers a device may use (default: all of them).
    pub matmul_drivers: MatMulDrivers,
    /// When `a @ a.t()` runs as a symmetric rank-k update (default: [`MatMulUseSyrk::Scientific`]).
    pub matmul_use_syrk: MatMulUseSyrk,
    /// Print one line per matmul launch: the triple, the shape, the mode and the driver tried.
    pub trace_matmul: bool,
    /// The per-stream cuTENSOR workspace in bytes; `0` runs cuTENSOR without a workspace. Read
    /// when a stream first needs one, so later changes do not resize streams already initialized.
    pub cutensor_workspace_bytes: usize,
    /// Compute descriptor of the einsum/tensordot calls with an `f32` or `Complex<f32>` output
    /// (cuTENSOR's own switch, standalone from [`CudaRuntimeFlags::compute_type_32f`]).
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
}

impl Default for CudaRuntimeFlags {
    fn default() -> Self {
        Self {
            compute_type_32f: ComputeType32F::Default,
            compute_type_64f: ComputeType64F::Default,
            compute_type_16f: ComputeType16F::Default,
            fixedpoint_mantissa_bits: 0,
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
        }
    }
}

static CUDA_FLAGS_DEFAULT: RwLock<CudaRuntimeFlags> = RwLock::new(CudaRuntimeFlags {
    compute_type_32f: ComputeType32F::Default,
    compute_type_64f: ComputeType64F::Default,
    compute_type_16f: ComputeType16F::Default,
    fixedpoint_mantissa_bits: 0,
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
});

/// Read the process-global default flags.
pub fn default_flags() -> CudaRuntimeFlags {
    *CUDA_FLAGS_DEFAULT.read().unwrap()
}

/// Set the process-global default flags. Affects devices whose flags are
/// `None` (resolved at launch time), not devices with pinned overrides.
pub fn set_default_flags(flags: CudaRuntimeFlags) {
    *CUDA_FLAGS_DEFAULT.write().unwrap() = flags;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hand-written default (a plain `usize` field cannot derive 128 MiB) matches the static
    /// the flags are read from.
    #[test]
    fn default_flags_carry_the_workspace_size() {
        let flags = default_flags();
        assert_eq!(flags.cutensor_workspace_bytes, DEFAULT_CUTENSOR_WORKSPACE_BYTES);
        assert_eq!(flags.cutensor_workspace_bytes, 128 << 20);
        assert_eq!(flags.matmul_drivers, MatMulDrivers::all());
        assert_eq!(flags.matmul_use_syrk, MatMulUseSyrk::Scientific);
        assert!(!flags.trace_matmul);
        #[cfg(cutensor_bindings)]
        {
            assert_eq!(flags.cutensor_compute_32f, crate::einsum::CutensorCompute32F::F32);
            assert_eq!(flags.cutensor_compute_64f, crate::einsum::CutensorCompute64F::F64);
            assert!(!flags.trace_einsum);
        }
        assert_eq!(CudaRuntimeFlags::default(), flags);
    }
}
