#![doc = include_str!("doc.md")]

pub(crate) mod error;
pub(crate) mod flags;
pub(crate) mod handle;
pub mod scalar;
pub(crate) mod version;
pub(crate) mod x_routine;

pub(crate) use error::check;
pub(crate) use handle::CusolverHandle;
pub use scalar::CusolverScalar;
pub(crate) use version::generic_entry_available;
pub(crate) use x_routine::{factorize_indefinite, Params, XWorkspace};
