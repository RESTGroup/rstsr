#![doc = include_str!("doc.md")]

pub(crate) mod error;
pub(crate) mod flags;
pub(crate) mod gate;
pub(crate) mod handle;
pub(crate) mod math;
pub(crate) mod route;
pub mod scalar;
pub(crate) mod symbols;
pub(crate) mod x_routine;
pub(crate) mod x_symbol;

pub(crate) use error::check;
pub(crate) use handle::CusolverHandle;
pub use scalar::CusolverScalar;
pub(crate) use x_routine::{factorize_indefinite, Params, XWorkspace};

/// Whether the generic non-symmetric eigensolver route (`cusolverDnXgeev`) is
/// reachable on the loaded library. This resolves the same symbol as the
/// driver and returns false when a runtime older than CUDA 12.6 Update 2
/// (cuSOLVER 11.7) lacks it.
pub fn geev_available() -> bool {
    x_symbol::geev_available()
}
