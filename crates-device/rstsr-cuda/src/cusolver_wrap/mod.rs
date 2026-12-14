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
