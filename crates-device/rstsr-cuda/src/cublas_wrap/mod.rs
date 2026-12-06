#![doc = include_str!("doc.md")]

mod error;
pub(crate) mod flags;
mod handle;
mod math;
mod scalar;

pub(crate) use error::check;
pub(crate) use handle::CublasHandle;
pub(crate) use math::{with_math_mode, MathMode};
pub use scalar::CublasScalar;
