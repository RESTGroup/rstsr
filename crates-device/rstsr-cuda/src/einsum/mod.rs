#![cfg_attr(not(rstsr_hip), doc = include_str!("doc.md"))]
#![cfg_attr(rstsr_hip, doc = include_str!("hip-doc.md"))]

pub mod cache;
pub mod engine;
pub mod flags;
pub mod parse;
pub mod path;
pub mod tensor;
pub mod tensordot;

pub use tensor::{einsum, einsum_f, einsum_with_output, einsum_with_output_f, TensorCudaEinsumFromAPI};
pub use tensordot::{tensordot, tensordot_f, tensordot_with_output, tensordot_with_output_f};
