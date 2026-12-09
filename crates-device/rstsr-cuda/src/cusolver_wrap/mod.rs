#![doc = include_str!("doc.md")]

pub(crate) mod error;
pub(crate) mod flags;
pub(crate) mod handle;
pub mod scalar;
pub(crate) mod x_routine;

pub(crate) use error::check;
pub(crate) use handle::CusolverHandle;
pub use scalar::CusolverScalar;
pub(crate) use x_routine::{Params, XWorkspace};
