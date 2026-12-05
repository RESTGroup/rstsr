//! The cuSOLVER machine layer: the per-stream handle, the status mapping, the
//! flag conversion, the math mode, and the workspace-size cache.
//!
//! Shaped like [`crate::cutensor_wrap`]: a public module wrapping the library's
//! unsafe globals. A `cusolverDnHandle_t` is documented thread-safe (unlike
//! cuBLAS), and the per-stream object already serializes its users, so the
//! handle carries no lock. The workspace-size query is a pure host call; the
//! sizes are cached per `(routine, dtype, n, triangle, math mode)` and the buffers are
//! allocated per call from the driver pool.

pub mod error;
pub mod flags;
pub mod handle;
pub mod math;
pub mod workspace;

pub use error::{check, status_error};
pub use handle::CusolverHandle;
pub use math::MathMode;
pub use workspace::WorkspaceKey;
