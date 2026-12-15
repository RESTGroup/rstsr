#![doc = include_str!("doc.md")]

pub(crate) mod error;
pub(crate) mod flags;
pub(crate) mod gate;
mod handle;
mod math;
mod scalar;
pub(crate) mod symbols;

pub(crate) use error::check;
pub(crate) use handle::CublasHandle;
pub(crate) use math::{
    reset_workspace, with_compute_scope, with_math_mode, with_math_mode_and_workspace, HandleComputeScope, MathMode,
    ScopeOutcome,
};
pub use scalar::CublasScalar;
