//! cuTENSOR-backed `einsum` and `tensordot` for [`DeviceCuda`](crate::device::DeviceCuda).
//!
//! The high-level contraction layer over [`cutensor_wrap`](crate::cutensor_wrap): subscript
//! parsing ([`parse`]), the `opt-einsum-path` contraction path, the step executor
//! ([`engine`]), the `opt-einsum-path` step planning ([`path`]) and the user
//! entries ([`tensor`], `tensordot`).
//! `tensordot` runs the engine's two-operand step only — there is no
//! view-GEMM or packed fallback on CUDA — so both entries need `libcutensor`
//! (dlopened at first use) and decline by name when it is not loadable.
//!
//! # Entries
//!
//! Free functions (through the prelude they are `rt::cuda::einsum` and
//! `rt::cuda::tensordot` and their twins): `einsum[_f]` allocates the output,
//! `einsum_with_output[_f]` writes a user view, `einsum_from[_f]`
//! ([`TensorCudaEinsumFromAPI`]) overwrites `self`; `tensordot[_f]` /
//! `tensordot_with_output[_f]` take the two operands and the axes. Everything
//! is the overwrite form (`beta = 0`): no accumulation entry.
//!
//! Operands follow the crate's view conventions (views or owned tensors,
//! dynamic rank internally, any input strides). `einsum` takes a
//! same-dtype operand list, as `rt::tblis::einsum` does; the served dtypes
//! are `f32`, `f64`, `Complex<f32>`, `Complex<f64>`, `f16` and `bf16`
//! (integers have no cuTENSOR descriptor). Mixed dtypes go through
//! `ext_tensordot`, which casts each operand to the promoted type first.
//!
//! # What is served
//!
//! Everything `opt-einsum-path` accepts and cuTENSOR computes correctly:
//! ellipsis, implicit output, diagonal (by view), broadcast (by stride-0
//! input view), reduction, permutation, Hadamard and outer products, and
//! multi-operand paths executed as pairwise steps. No conjugate parameter:
//! conjugation is a [`cutensor_wrap`](crate::cutensor_wrap) one-shot with
//! `CUTENSOR_OP_CONJ`, e.g.
//! the trace of the conjugate as one step by hand:
//!
//! ```text
//! cutensor_wrap::contract(&dev, a.view(), &[0, 1],
//!     cudarc::cutensor::sys::cutensorOperator_t::CUTENSOR_OP_CONJ,
//!     a.view(), &[1, 0], ident, None, d.view_mut(), &[], one, zero, desc, None)
//! ```
//!
//! # Plan reuse
//!
//! Every step runs through the per-ordinal **plan cache** ([`cache`]): a
//! step's plan depends only on its family, dtype, operand facts, modes,
//! descriptor and workspace budget, so repeated shapes execute the cached
//! plan (~2 us) instead of re-planning (20-50 us). Descriptors are declared
//! at the element-size alignment, so one plan serves every buffer of a
//! shape.
//!
//! # Flags
//!
//! [`CudaRuntimeFlags`](crate::flags::CudaRuntimeFlags) carries the standalone cuTENSOR switches
//! (the matmul
//! `compute_type_*` fields are not read here): [`CutensorCompute32F`] /
//! [`CutensorCompute64F`] pick the internal precision by the output family,
//! `trace_einsum` prints one line per step, and
//! `cutensor_workspace_bytes` sizes the per-stream workspace. A mode the
//! output type cannot serve — or whose descriptor symbol the loaded library
//! lacks — resolves to the strict descriptor; a descriptor the hardware
//! declines at plan time retries the step once with the strict descriptor.
//!
//! # Numerics
//!
//! Each step accumulates in fp32 for `f16` / `bf16` operands (cuTENSOR's
//! `32F` compute) and stores intermediates in the operand dtype; reduced
//! precision descriptors (`TF32`, ...) lower the per-step accuracy per the
//! descriptor. Results match the CPU within the dtype's summation error.

pub mod cache;
pub mod engine;
pub mod flags;
pub mod parse;
pub mod path;
pub mod tensor;
pub mod tensordot;

pub use flags::{CutensorCompute32F, CutensorCompute64F, CutensorComputeMode};
pub use tensor::{einsum, einsum_f, einsum_with_output, einsum_with_output_f, TensorCudaEinsumFromAPI};
pub use tensordot::{tensordot, tensordot_f, tensordot_with_output, tensordot_with_output_f};
