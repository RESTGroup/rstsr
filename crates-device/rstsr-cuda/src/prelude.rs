//! User-facing prelude of rstsr-cuda.
//!
//! Glob the whole prelude for the device types and traits:
//!
//! ```
//! use rstsr_cuda::prelude::*;
//! ```
//!
//! - [`rstsr_traits`]: the API traits ([`CudaSyncAPI`], [`TensorCudaMatMulAPI`],
//!   [`TensorPinnedHostViewAPI`], ...).
//! - [`rstsr_structs`]: the device, buffer, and compute-mode types ([`DeviceCuda`],
//!   [`CudaStreamObj`], [`CudaEvent`], [`ComputeMode`], [`ComputePolicy`], [`ComputeRule`], ...).
//! - [`rstsr_funcs`]: free functions (`device`, `device_count`, `is_available`, `synchronize`,
//!   ...), not globbed into the root (the `rstsr-core`/`rstsr` convention); through the `rstsr`
//!   facade they are reachable as `rt::cuda::*`.
//! - [`linalg`]: the linalg-side free functions (`poisoned`, `poisoned_f`), reachable through the
//!   `rstsr` facade as `rt::cuda::linalg::*`.
//!
//! The `rstsr` facade crate forwards these namespaces under its `cuda` feature.

pub mod rstsr_traits {
    #[cfg(cutensor_bindings)]
    pub use crate::einsum::TensorCudaEinsumFromAPI;
    pub use crate::matmul::TensorCudaMatMulAPI;
    pub use crate::pinned::{TensorPinnedHostViewAPI, TensorPinnedHostViewMutAPI};
    pub use crate::sync::CudaSyncAPI;
}

pub mod rstsr_structs {
    pub use crate::buffer::CudaBuffer;
    pub use crate::compute_mode::{
        ComputeMode, ComputeOpFamily, ComputePolicy, ComputeRule, FixedMantissaBits, MatMulResolution, MatMulRoute,
        OutputType, Reduction, ResolutionVerdict, WorkspaceOom, WorkspacePolicy, WorkspaceSizing,
    };
    pub use crate::device::DeviceCuda;
    #[cfg(cutensor_bindings)]
    pub use crate::einsum::{CutensorCompute32F, CutensorCompute64F};
    pub use crate::event::CudaEvent;
    pub use crate::flags::CudaRuntimeFlags;
    pub use crate::linalg::LinalgPoison;
    pub use crate::matmul::{GemmDriver, MatMulDrivers, MatMulUseSyrk, MatMulWithPolicy};
    pub use crate::pinned::{pinned_flags, DeviceCudaPinned, PinnedBuffer};
    pub use crate::registry::CudaOrdinalObj;
    pub use crate::stream::CudaStreamObj;
}

pub mod rstsr_funcs {
    pub use crate::device::{device, device_f, memory_info, memory_info_f};
    #[cfg(cutensor_bindings)]
    pub use crate::einsum::{
        einsum, einsum_f, einsum_with_output, einsum_with_output_f, tensordot, tensordot_f, tensordot_with_output,
        tensordot_with_output_f,
    };
    pub use crate::flags::{default_flags, set_default_flags};
    pub use crate::registry::{device_count, is_available};
    pub use crate::sync::{synchronize, synchronize_f, synchronize_tensor, synchronize_tensor_f};
}

pub mod linalg {
    pub use crate::linalg::{poisoned, poisoned_f};
}

// final re-exports

pub use rstsr_structs::*;
pub use rstsr_traits::*;

pub use crate::compute_mode;
#[cfg(cutensor_bindings)]
pub use crate::cutensor_wrap;
#[cfg(cutensor_bindings)]
pub use crate::einsum;
