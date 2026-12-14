//! Device-internal development prelude of rstsr-cuda.
//!
//! Internal modules glob this for one-line imports. The user-facing surface
//! lives in [`crate::prelude`].

pub use crate::buffer::CudaBuffer;
pub use crate::compute_mode::{
    ComputeMode, ComputeOpFamily, ComputePolicy, ComputeRule, FixedMantissaBits, MatMulResolution, MatMulRoute,
    OutputType, Reduction, ResolutionVerdict, WorkspaceOom, WorkspacePolicy, WorkspaceSizing,
};
#[cfg(cutensor_bindings)]
pub use crate::cutensor_wrap;
pub use crate::device::DeviceCuda;
pub use crate::dtype::CudaBlasFloat;
#[cfg(cutensor_bindings)]
pub use crate::einsum::{CutensorCompute32F, CutensorCompute64F, CutensorComputeMode};
pub use crate::event::CudaEvent;
pub use crate::flags::{default_flags, set_default_flags, CudaRuntimeFlags};
pub use crate::matmul::{MatMulDrivers, MatMulUseSyrk, MatMulWithPolicy, TensorCudaMatMulAPI};
pub use crate::pinned::{DeviceCudaPinned, PinnedBuffer, TensorPinnedHostViewAPI, TensorPinnedHostViewMutAPI};
pub use crate::registry::CudaOrdinalObj;
pub use crate::stream::CudaStreamObj;
pub use crate::sync::CudaSyncAPI;
pub use rstsr_core::prelude_dev::*;
