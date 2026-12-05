//! The cuSOLVER machine layer: the per-stream handle, the status mapping and
//! the flag conversion. Every item here is `pub(crate)` but the scalar trait,
//! a supertrait of the public routine traits. A `cusolverDnHandle_t` is
//! documented thread-safe (unlike cuBLAS), so the handle carries no lock; the
//! workspace size is queried on every call (a pure host call) and the buffer
//! is allocated from the stream pool.

pub(crate) mod error;
pub(crate) mod flags;
pub(crate) mod handle;
pub mod scalar;

pub(crate) use error::check;
pub(crate) use handle::CusolverHandle;
pub use scalar::CusolverScalar;
