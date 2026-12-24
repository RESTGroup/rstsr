//! RSTSR HIP (ROCm) device backend — the `rstsr-cuda` twin on `hiprc`.
//!
//! Most modules are shared through **symlinks** into `../rstsr-cuda/src/`
//! (one physical source tree compiled against cudarc or
//! `hiprc::import_as_cuda`). Crate identity and HIP-specific numerical
//! exceptions remain real files; shared files select HIP arms on the
//! crate-private `cfg(rstsr_hip)` set by the build script.
//!
//! - [`DeviceHip`]: the canonical HIP device type (a zero-cost alias of the shared `DeviceCuda`
//!   struct the shared tree spells; both spellings are the same nominal type).
//! - [`hiprc`] / [`cudarc`]: the `hiprc` bindings and its `import_as_cuda` layer under the name the
//!   shared sources spell, so their `use cudarc::…` lines compile unchanged.
//!
//! The module list mirrors `rstsr-cuda`'s `lib.rs`; see that crate's
//! documentation for the per-module surface and the execution model (it is the
//! same code: streams, kernels through hipRTC code objects, hipBLAS/hipBLASLt/
//! hipSOLVER machine layers, hipTensor where the hardware serves).
//!
//! HIP-specific facts: the MSRV is 1.88 (hiprc 0.3.0) and the facade `hip`
//! feature raises the build's MSRV accordingly; an ABI node is pinned with one
//! `rocm-*` / `dtk-*` feature on this crate or the facade, and with none hiprc
//! detects it. A node selects the bindings, not the runtime libraries, so a DTK
//! build still needs its loader environment; the environment and cache use the
//! HIP-native `RSTSR_HIP_*` / `rstsr/hip` names; the default compute
//! policy is `Effective`, with `Emulated`/`Reduced` (and hipSOLVER
//! `Pedantic`/`Performant`) refused rather than silently substituted; complex
//! eigh runs after a HIP-only Hermitian-diagonal canonicalization. The
//! authoritative support statement — versions, features, policies, supported
//! surface and current refusals — is `support.md` in the crate root.

#![doc = include_str!("../support.md")]
#![allow(clippy::needless_return)]
// Allow `a % b == 0` instead of `is_multiple_of`, which is only stabilized after rustc 1.89.
#![allow(clippy::manual_is_multiple_of)]

pub mod adv_index_ops;
pub mod arg_ops;
pub mod assignment;
pub(crate) mod backend;
pub mod buffer;
pub mod compute_mode;
pub mod conversion;
pub mod cpu;
pub mod creation;
pub mod cublas_wrap;
pub mod cusolver_wrap;
#[cfg(cutensor_bindings)]
pub mod cutensor_wrap;
pub mod device;
pub mod driver_impl;
pub mod dtype;
#[cfg(cutensor_bindings)]
pub mod einsum;
pub mod error;
pub mod event;
pub mod flags;
pub mod format;
pub mod isin_ops;
pub mod kernel;
pub(crate) mod kernels;
pub mod linalg;
pub mod matmul;
pub mod pinned;
pub mod prelude;
pub mod prelude_dev;

pub(crate) mod kernels_ops;
pub mod operators;
pub mod reduce_ops;
pub mod registry;
pub mod scan_ops;
pub mod search_ops;
pub mod sort_ops;
pub mod stream;
pub mod sync;
pub mod transfer;
pub mod unique_ops;

/// Re-exported HIP bindings (`hiprc`, and the `import_as_cuda` compatibility
/// layer under the name the shared sources spell).
pub use hiprc;
pub use hiprc::import_as_cuda as cudarc;

/// The canonical HIP device name: the shared tree spells the struct
/// `DeviceCuda`; both spellings are the same zero-cost type.
pub use crate::device::DeviceCuda as DeviceHip;
