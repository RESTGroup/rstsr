//! The einsum entries: `einsum[_f]`, `einsum_with_output[_f]` and the
//! `einsum_from[_f]` trait, mirroring `rt::tblis`.
//!
//! Everything is the overwrite form: the output (allocated or given) is
//! written by the final step, never accumulated. The served dtypes are the
//! cuTENSOR ones (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`, `f16`,
//! `bf16`); the operand list is same-dtype (`TensorViewListAPI`), as tblis.
//! `libcutensor` must be loadable — the entries decline by name otherwise,
//! with no fallback engine.
//!
//! Rust layouts may carry negative strides (flipped or stepped views, and a
//! diagonal's summed stride), and the entries add no dedicated materialization
//! for them. A negative-stride operand or output reaches the tensor descriptor:
//! its `tensor descriptor: negative stride ...` refusal is recorded as a rule
//! decline, so the entry normally returns `UnImplemented` (`no serving compute
//! rule`) with that refusal among the reasons; only the low-level
//! [`cutensor_wrap`] API returns that `InvalidValue`
//! directly. The pre-existing stride-0 broadcast retry can copy all operands on
//! a decline and accept a negative operand; a negative output is never
//! materialized. Zero-extent short-circuits run before descriptors.
//!
//! Conjugation is not a parameter: it is a `cutensor_wrap`
//! one-shot with `CUTENSOR_OP_CONJ` (advanced usage; see the module doc of
//! `einsum`).

use crate::backend::BACKEND_LOWER as backend;
use crate::cutensor_wrap::CutensorDType;
use crate::einsum::engine::{alloc_contig, run_plan};
use crate::einsum::parse::{self, ZeroCase};
use crate::einsum::path;
use crate::einsum::tensordot::zeros_tensor;
use crate::prelude_dev::*;
use opt_einsum_path::paths::PathOptimizer;
use opt_einsum_path::typing::SizeLimitType;

/// The shared entry body: device checks, parse, zero-extent short-circuit,
/// path, allocation, the step loop.
pub(crate) fn einsum_with_option_output<T>(
    subscripts: &str,
    operands: impl TensorViewListAPI<T, DeviceCuda>,
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
    output: Option<TensorViewMut<'_, T, DeviceCuda, IxD>>,
) -> Result<Option<Tensor<T, DeviceCuda, IxD>>>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    let views = operands.view_list();
    rstsr_assert!(!views.is_empty(), InvalidValue, "{backend} einsum: at least one operand is required")?;
    let dev = views[0].device().clone();
    for (i, v) in views.iter().enumerate().skip(1) {
        rstsr_assert!(
            v.device().same_device(&dev),
            DeviceMismatch,
            "{backend} einsum: operand {i} is on another device than operand 0"
        )?;
    }
    let shapes: Vec<Vec<usize>> = views.iter().map(|v| v.shape().to_vec()).collect();
    let problem = parse::parse(subscripts, &shapes)?;
    let out_shape = problem.output_shape();

    // A user output: non-negative strides (negative ones are refused), not a broadcast view.
    if let Some(out) = output.as_ref() {
        rstsr_assert!(
            !out.layout().is_broadcasted(),
            InvalidLayout,
            "{backend} einsum: the output must not be a broadcast view (stride 0 with extent > 1)"
        )?;
        rstsr_assert_eq!(
            out.shape().as_slice(),
            out_shape.as_slice(),
            InvalidLayout,
            "{backend} einsum: the output's shape does not match the contraction"
        )?;
    }

    match problem.zero_case() {
        ZeroCase::None => {},
        // An empty output: nothing to write; a summed empty label: zeros.
        ZeroCase::OutputEmpty => {
            return match output {
                Some(_) => Ok(None),
                None => Ok(Some(alloc_contig::<T>(&dev, &out_shape)?)),
            };
        },
        ZeroCase::Zerofill => {
            return match output {
                Some(out) => {
                    crate::einsum::tensordot::fill_zeros(&dev, out)?;
                    Ok(None)
                },
                None => Ok(Some(zeros_tensor::<T>(&dev, &out_shape)?)),
            };
        },
    }
    if let Some(out) = output {
        einsum_into(&dev, &problem, subscripts, &shapes, &views, optimize, memory_limit, out)?;
        return Ok(None);
    }
    let mut out = alloc_contig::<T>(&dev, &out_shape)?;
    einsum_into(&dev, &problem, subscripts, &shapes, &views, optimize, memory_limit, out.view_mut())?;
    Ok(Some(out))
}

/// Parse the path (after the caller's zero short-circuit) and run the steps
/// into `out`.
#[allow(clippy::too_many_arguments)]
fn einsum_into<T>(
    dev: &DeviceCuda,
    problem: &parse::Problem,
    subscripts: &str,
    shapes: &[Vec<usize>],
    views: &[TensorView<'_, T, DeviceCuda, IxD>],
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
    out: TensorViewMut<'_, T, DeviceCuda, IxD>,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    if dev.ordinal_obj().cutensor().is_none() {
        return Err(rstsr_error!(UnImplemented, "{backend} einsum: {}", crate::backend::TENSOR_NOT_LOADABLE));
    }
    let steps = path::plan(subscripts, shapes, optimize, memory_limit)?;
    run_plan(dev, problem, &steps, views, out)
}

/// Perform an einsum contraction on the CUDA device through the cuTENSOR
/// engine.
///
/// The subscripts follow the NumPy rules (whitespace ignored, `...`, the
/// implicit output of the labels occurring once); the operands enter as a
/// same-dtype list — a tuple, a slice, an array of tensors or references
/// ([`TensorViewListAPI`]). `optimize` picks the contraction-path optimizer
/// (see `opt_einsum_path`; `true` is the usual choice; `false` is one step of
/// all the operands: a contraction for two, a cuTENSOR trinary contraction for
/// three, refused for four or more) and `memory_limit` bounds the largest
/// intermediate it may plan (`None` for no bound).
///
/// Operands may use any non-negative strides, offsets and transposed or
/// strided views, or extent-1 broadcast views. A negative-stride operand reaches
/// the tensor descriptor, whose `tensor descriptor: negative stride ...` refusal
/// is normally reported as `UnImplemented` (`no serving compute rule`) with that
/// refusal among the reasons; the module page covers the stride-0 broadcast
/// retry that can copy operands on a decline and accept one. The entries add no
/// dedicated negative-stride materialization.
///
/// This entry needs `libcutensor` (dlopened at first use) and declines by
/// name when it is not loadable. Conjugation is not a parameter; it is a
/// `cutensor_wrap` one-shot with `CUTENSOR_OP_CONJ`.
#[cfg_attr(
    rstsr_hip,
    doc = r#"```no_run
# use rstsr::prelude::*;
# let device = rstsr::prelude::hip::DeviceHip::new(0);
let a = rt::arange((12., &device)).into_shape([3, 4]);
let b = rt::arange((20., &device)).into_shape([4, 5]);
let c = rt::hip::einsum("ij,jk->ik", [&a, &b], true, None);
println!("{:?}", c.shape());
# assert_eq!(c.shape(), &[3, 5]);
```"#
)]
#[cfg_attr(
    not(rstsr_hip),
    doc = r#"```no_run
# use rstsr::prelude::*;
# let device = rstsr::prelude::cuda::DeviceCuda::new(0);
let a = rt::arange((12., &device)).into_shape([3, 4]);
let b = rt::arange((20., &device)).into_shape([4, 5]);
let c = rt::cuda::einsum("ij,jk->ik", [&a, &b], true, None);
println!("{:?}", c.shape());
# assert_eq!(c.shape(), &[3, 5]);
```"#
)]
pub fn einsum<T>(
    subscripts: &str,
    operands: impl TensorViewListAPI<T, DeviceCuda>,
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
) -> Tensor<T, DeviceCuda, IxD>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    einsum_f(subscripts, operands, optimize, memory_limit).rstsr_unwrap()
}

/// Fallible form of [`einsum`].
pub fn einsum_f<T>(
    subscripts: &str,
    operands: impl TensorViewListAPI<T, DeviceCuda>,
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
) -> Result<Tensor<T, DeviceCuda, IxD>>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    Ok(einsum_with_option_output(subscripts, operands, optimize, memory_limit, None)?
        .expect("the caller gave no output slot"))
}

/// Perform an einsum contraction, writing the result into `output`
/// (overwritten, any non-broadcast, non-negative strides; a negative-stride
/// output is refused when a step runs — normally as `UnImplemented`, `no
/// serving compute rule`, with the descriptor's `tensor descriptor: negative
/// stride ...` refusal among the reasons). The output's shape must match the
/// contraction.
pub fn einsum_with_output<T, D>(
    subscripts: &str,
    operands: impl TensorViewListAPI<T, DeviceCuda>,
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
    output: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = D>,
) where
    T: CutensorDType,
    T::Scalar: num::One,
    D: DimAPI,
{
    einsum_with_output_f(subscripts, operands, optimize, memory_limit, output).rstsr_unwrap()
}

/// Fallible form of [`einsum_with_output`].
pub fn einsum_with_output_f<T, D>(
    subscripts: &str,
    operands: impl TensorViewListAPI<T, DeviceCuda>,
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
    mut output: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = D>,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
    D: DimAPI,
{
    let out = output.view_mut().into_dim::<IxD>();
    einsum_with_option_output(subscripts, operands, optimize, memory_limit, Some(out)).map(|_| ())
}

/// Perform an einsum contraction in place: `self` is the output and is
/// overwritten (the `rt::tblis` `einsum_from` shape). `self` may not appear
/// among the operands. `self` may be a strided view with non-negative strides;
/// a negative-stride output is refused when a step runs — normally as
/// `UnImplemented`, `no serving compute rule`, with the descriptor's
/// `tensor descriptor: negative stride ...` refusal among the reasons.
pub trait TensorCudaEinsumFromAPI<T>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    /// Perform an einsum contraction in place. See [`einsum`].
    fn einsum_from(
        &mut self,
        subscripts: &str,
        operands: impl TensorViewListAPI<T, DeviceCuda>,
        optimize: impl PathOptimizer,
        memory_limit: impl Into<SizeLimitType>,
    );

    /// Fallible form of [`einsum_from`](Self::einsum_from).
    fn einsum_from_f(
        &mut self,
        subscripts: &str,
        operands: impl TensorViewListAPI<T, DeviceCuda>,
        optimize: impl PathOptimizer,
        memory_limit: impl Into<SizeLimitType>,
    ) -> Result<()>;
}

impl<R, T> TensorCudaEinsumFromAPI<T> for TensorAny<R, T, DeviceCuda, IxD>
where
    R: DataMutAPI<Data = CudaBuffer<T>>,
    T: CutensorDType,
    T::Scalar: num::One,
{
    fn einsum_from(
        &mut self,
        subscripts: &str,
        operands: impl TensorViewListAPI<T, DeviceCuda>,
        optimize: impl PathOptimizer,
        memory_limit: impl Into<SizeLimitType>,
    ) {
        self.einsum_from_f(subscripts, operands, optimize, memory_limit).rstsr_unwrap()
    }

    fn einsum_from_f(
        &mut self,
        subscripts: &str,
        operands: impl TensorViewListAPI<T, DeviceCuda>,
        optimize: impl PathOptimizer,
        memory_limit: impl Into<SizeLimitType>,
    ) -> Result<()> {
        einsum_with_output_f(subscripts, operands, optimize, memory_limit, self.view_mut())
    }
}
