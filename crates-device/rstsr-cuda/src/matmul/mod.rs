#![cfg_attr(not(rstsr_hip), doc = include_str!("doc.md"))]
#![cfg_attr(rstsr_hip, doc = include_str!("hip-doc.md"))]

pub(crate) mod cublas_args;
pub(crate) mod drivers;
pub(crate) mod geom;
pub(crate) mod inner;
pub mod tensor;

mod flags;
mod notice;

pub use drivers::GemmDriver;
pub use flags::{MatMulDrivers, MatMulUseSyrk};
pub use tensor::{MatMulWithPolicy, TensorCudaMatMulAPI};
