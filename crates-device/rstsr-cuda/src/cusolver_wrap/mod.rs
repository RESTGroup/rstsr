#![doc = include_str!("doc.md")]

pub(crate) mod error;
pub(crate) mod flags;
// The gate, the scope and the symbol probes are consumed by the linalg compute-policy wiring;
// until a driver calls them the compiler sees them as dead.
#[allow(dead_code)]
pub(crate) mod gate;
pub(crate) mod handle;
#[allow(dead_code)]
pub(crate) mod math;
pub(crate) mod route;
pub mod scalar;
#[allow(dead_code)]
pub(crate) mod symbols;
pub(crate) mod x_routine;
pub(crate) mod x_symbol;

pub(crate) use error::check;
pub(crate) use handle::CusolverHandle;
#[allow(unused_imports)]
pub(crate) use math::{CusolverHandleScope, CusolverMathMode};
pub use scalar::CusolverScalar;
pub(crate) use x_routine::{factorize_indefinite, Params, XWorkspace};
