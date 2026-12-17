//! The tensordot entries and the device impls, on the cuTENSOR engine.
//!
//! `tensordot` is the two-operand case of the einsum engine: the axes pair
//! becomes the subscripts ([`tensordot_to_einsum_str`]) and one
//! `contract_step` runs. There is no
//! view-GEMM or packed tier on CUDA and no fallback engine: `libcutensor`
//! must be loadable, or the call declines by name.
//!
//! Operand and output views may use any non-negative strides, offsets and
//! transposed or strided layouts, or extent-1 broadcast views. Rust layouts may
//! carry negative strides (flipped or stepped views), and the entries add no
//! dedicated materialization for them. When a step runs, the descriptor's
//! `InvalidValue` (`tensor descriptor: negative stride ...`) is recorded as a
//! rule decline; an exhausted list normally returns `UnImplemented` (`no
//! serving compute rule`) with that refusal among the reasons, while only the
//! low-level [`cutensor_wrap`] API surfaces that
//! `InvalidValue` directly. Incidental copies: the stride-0 broadcast retry can
//! copy all operands on a decline and accept a negative operand (the output is
//! never copied); mixed-dtype `ext_tensordot` casts a differing-dtype operand to a
//! dense copy, losing its negative strides, while an operand already in the
//! promoted type is borrowed. Zero-extent short-circuits run before descriptors.
//!
//! The core [`DeviceTensordotAPI`] impl (same dtype,
//! uninitialized output) replaces the former view-GEMM impl of `crate::linalg`;
//! [`DeviceExtTensordotAPI`] casts each operand to the promoted type first
//! (no copy when it already is the promoted type) and runs the same step.

use crate::backend::BACKEND_LOWER as backend;
use crate::cutensor_wrap::CutensorDType;
use crate::dtype::CudaDType;
use crate::einsum::engine::{alloc_contig, contig_layout, run_step, Family};
use crate::einsum::parse::{self, Problem, ZeroCase};
use crate::prelude_dev::*;
use rstsr_dtype_traits::{DTypeCastAPI, DTypePromoteAPI};

/// The parsed two-operand problem of a tensordot: subscripts from the axes
/// pair, shapes from the operands.
pub(crate) fn tensordot_problem<T>(
    a: &TensorView<'_, T, DeviceCuda, IxD>,
    b: &TensorView<'_, T, DeviceCuda, IxD>,
    axes: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) -> Result<Problem> {
    let subscripts = tensordot_to_einsum_str(a.ndim(), b.ndim(), axes)?;
    parse::parse(&subscripts, &[a.shape().to_vec(), b.shape().to_vec()])
}

/// Run the parsed two-operand contraction into `out` (overwritten, any
/// non-negative strides; a broadcast output is refused). The engine of
/// [`tensordot_f`], [`tensordot_with_output_f`] and the device impls.
pub(crate) fn tensordot_into<T>(
    dev: &DeviceCuda,
    problem: &Problem,
    a: &TensorView<'_, T, DeviceCuda, IxD>,
    b: &TensorView<'_, T, DeviceCuda, IxD>,
    mut out: TensorViewMut<'_, T, DeviceCuda, IxD>,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    if dev.ordinal_obj().cutensor().is_none() {
        return Err(rstsr_error!(UnImplemented, "{backend} tensordot: {}", crate::backend::TENSOR_NOT_LOADABLE));
    }
    if out.layout().is_broadcasted() {
        return Err(rstsr_error!(
            InvalidLayout,
            "{backend} tensordot: the output must not be a broadcast view (stride 0 with extent > 1)"
        ));
    }
    rstsr_assert_eq!(
        out.shape().as_slice(),
        problem.output_shape().as_slice(),
        InvalidLayout,
        "{backend} tensordot: the output's shape does not match the contraction"
    )?;
    match problem.zero_case() {
        ZeroCase::None => {},
        ZeroCase::OutputEmpty => return Ok(()),
        ZeroCase::Zerofill => return fill_zeros(dev, out),
    }

    let modes_d: Vec<i32> = problem.output_subscript.chars().map(|c| problem.mode(c)).collect();

    let terms: Vec<&str> = problem.input_subscripts.split(',').collect();
    rstsr_assert_eq!(terms.len(), 2, RuntimeError, "{backend} tensordot: expected two subscript terms")?;
    let pa = parse::plan_operand(terms[0], a.layout(), problem)?;
    let pb = parse::plan_operand(terms[1], b.layout(), problem)?;
    let a_pre = view_with_layout(a, pa.layout.clone())?;
    let b_pre = view_with_layout(b, pb.layout.clone())?;

    run_step::<T>(dev, Family::Contract, &vec![(&a_pre, &pa), (&b_pre, &pb)], &mut out, &modes_d)
}

/// The same storage carried onto a fresh layout (a step's prepared view).
pub(crate) fn view_with_layout<'a, T: CutensorDType>(
    view: &'a TensorView<'a, T, DeviceCuda, IxD>,
    layout: Layout<IxD>,
) -> Result<TensorView<'a, T, DeviceCuda, IxD>> {
    let storage = Storage::new(DataRef::from(view.raw()), view.device().clone());
    // SAFETY: the prepared layout is derived from the operand's validated
    // layout (a diagonal's largest address is the operand's own corner
    // element, a broadcast axis never advances), so it stays in bounds.
    unsafe { Ok(TensorBase::new_unchecked(storage, layout)) }
}

/// Fill `out` with zeros (the empty-summed-label result): one zero element,
/// broadcast-assigned over the layout.
pub(crate) fn fill_zeros<T: CutensorDType>(
    dev: &DeviceCuda,
    mut out: TensorViewMut<'_, T, DeviceCuda, IxD>,
) -> Result<()> {
    if out.size() == 0 {
        return Ok(());
    }
    let raw = CudaBuffer::<T>::new_f(dev.stream(), 1)?;
    // A contiguous byte memset is the zero element of every served dtype.
    crate::transfer::memset_zero(&raw)?;
    let zeros = Tensor::new_f(Storage::new(DataOwned::from(raw), dev.clone()), contig_layout(dev, &[1]))?;
    TensorAssignAPI::assign_f(&mut out, zeros.view())
}

/// A zeros tensor of `shape` (contiguous).
pub(crate) fn zeros_tensor<T: CutensorDType>(dev: &DeviceCuda, shape: &[usize]) -> Result<Tensor<T, DeviceCuda, IxD>> {
    let n: usize = shape.iter().product();
    let raw = CudaBuffer::<T>::new_f(dev.stream(), n)?;
    crate::transfer::memset_zero(&raw)?;
    Tensor::new_f(Storage::new(DataOwned::from(raw), dev.clone()), contig_layout(dev, shape))
}

/// The shared entry body: device checks, parse, allocate (or the user's
/// output), one step.
pub(crate) fn tensordot_with_option_output<T, DA, DB>(
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DB>,
    axes: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    output: Option<TensorViewMut<'_, T, DeviceCuda, IxD>>,
) -> Result<Option<Tensor<T, DeviceCuda, IxD>>>
where
    T: CutensorDType,
    T::Scalar: num::One,
    DA: DimAPI,
    DB: DimAPI,
{
    let a = a.view().into_dim::<IxD>();
    let b = b.view().into_dim::<IxD>();
    let dev = a.device().clone();
    rstsr_assert!(b.device().same_device(&dev), DeviceMismatch, "{backend} tensordot: operands on different devices")?;
    let problem = tensordot_problem(&a, &b, axes)?;
    let out_shape = problem.output_shape();
    if let Some(out) = output {
        tensordot_into(&dev, &problem, &a, &b, out)?;
        return Ok(None);
    }
    if problem.zero_case() == ZeroCase::Zerofill {
        return Ok(Some(zeros_tensor::<T>(&dev, &out_shape)?));
    }
    // An empty output needs no initialization at all.
    let mut out = alloc_contig::<T>(&dev, &out_shape)?;
    tensordot_into(&dev, &problem, &a, &b, out.view_mut())?;
    Ok(Some(out))
}

/// Perform tensordot on the CUDA device through the cuTENSOR engine.
///
/// Contracts the axes of `a` given by `axes` with the corresponding axes of
/// `b` (same overloads as `rt::tensordot`): an integer `n` (the last `n`
/// axes of `a` against the first `n` of `b`), `None` for the default
/// `n = 2`, or an explicit pair. The result holds the non-contracted axes of
/// `a` (in order) then those of `b` (in order).
///
/// Operand and output views may use any non-negative strides, offsets and
/// transposed or strided layouts, or extent-1 broadcast views. A negative-stride
/// operand or output is normally reported as `UnImplemented` (`no serving
/// compute rule`) with the descriptor's `tensor descriptor: negative stride ...`
/// refusal among the reasons; the stride-0 broadcast retry can copy all operands
/// on a decline and accept a negative operand, and mixed-dtype `ext_tensordot`
/// can copy a differing-dtype operand through its cast. The entries add no
/// dedicated negative-stride materialization and never materialize the output.
/// Zero-extent short-circuits run before descriptors.
///
/// This entry needs `libcutensor` (dlopened at first use) and declines by
/// name when it is not loadable — CUDA has no fallback contraction engine.
/// The served dtypes are the cuTENSOR ones: `f32`, `f64`, `Complex<f32>`,
/// `Complex<f64>`, `f16`, `bf16`.
#[cfg_attr(
    rstsr_hip,
    doc = r#"```no_run
# use rstsr::prelude::*;
# let device = rstsr::prelude::hip::DeviceHip::new(0);
let a = rt::arange((12., &device)).into_shape([3, 4]);
let b = rt::arange((20., &device)).into_shape([4, 5]);
let c = rt::hip::tensordot(&a, &b, 1);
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
let c = rt::cuda::tensordot(&a, &b, 1);
println!("{:?}", c.shape());
# assert_eq!(c.shape(), &[3, 5]);
```"#
)]
pub fn tensordot<T, DA, DB>(
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DB>,
    axes: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) -> Tensor<T, DeviceCuda, IxD>
where
    T: CutensorDType,
    T::Scalar: num::One,
    DA: DimAPI,
    DB: DimAPI,
{
    tensordot_f(a, b, axes).rstsr_unwrap()
}

/// Fallible form of [`tensordot`].
pub fn tensordot_f<T, DA, DB>(
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DB>,
    axes: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) -> Result<Tensor<T, DeviceCuda, IxD>>
where
    T: CutensorDType,
    T::Scalar: num::One,
    DA: DimAPI,
    DB: DimAPI,
{
    Ok(tensordot_with_option_output(a, b, axes, None)?.expect("the caller gave no output slot"))
}

/// Perform tensordot, writing the result into `output` (overwritten, any
/// non-broadcast, non-negative strides; a negative-stride output is refused
/// when a step runs — normally as `UnImplemented`, `no serving compute rule`,
/// with the descriptor's `tensor descriptor: negative stride ...` refusal among
/// the reasons). The output's shape must match the contraction.
pub fn tensordot_with_output<T, DA, DB, DC>(
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DB>,
    axes: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    output: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = DC>,
) where
    T: CutensorDType,
    T::Scalar: num::One,
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
{
    tensordot_with_output_f(a, b, axes, output).rstsr_unwrap()
}

/// Fallible form of [`tensordot_with_output`].
pub fn tensordot_with_output_f<T, DA, DB, DC>(
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = DB>,
    axes: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    mut output: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = DC>,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
{
    let out = output.view_mut().into_dim::<IxD>();
    tensordot_with_option_output(a, b, axes, Some(out)).map(|_| ())
}

/* #region device impls */

/// `tensordot` through the engine: same dtype, uninitialized output. This
/// impl replaces the former view-GEMM impl of `crate::linalg` — CUDA has no
/// view-GEMM or packed tier any more.
impl<T, DA, DB, DC> DeviceTensordotAPI<T, T, T, DA, DB, DC> for DeviceCuda
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CutensorDType,
    T::Scalar: num::One,
{
    fn tensordot(
        &self,
        c: &mut CudaBuffer<MaybeUninit<T>>,
        lc: &Layout<DC>,
        a: &CudaBuffer<T>,
        la: &Layout<DA>,
        b: &CudaBuffer<T>,
        lb: &Layout<DB>,
        axes_a: &[isize],
        axes_b: &[isize],
    ) -> Result<()> {
        let a_view = buffer_view(a, la, self)?;
        let b_view = buffer_view(b, lb, self)?;
        let problem = tensordot_problem(&a_view, &b_view, (axes_a.to_vec(), axes_b.to_vec()))?;
        // The output buffer aliased as `T`: the step overwrites (or zero
        // fills) every element of the layout before any read — the
        // `matmul_uninit` contract. `CudaBuffer<MaybeUninit<T>>` and
        // `CudaBuffer<T>` have the same layout (the element type appears
        // only in the slice's phantom).
        // SAFETY: as above.
        let c_t: &mut CudaBuffer<T> = unsafe { &mut *((c as *mut CudaBuffer<MaybeUninit<T>>).cast::<CudaBuffer<T>>()) };
        let mut out = TensorBase::new_f(Storage::new(DataMut::from(c_t), self.clone()), layout_to_dyn(lc)?)?;
        match problem.zero_case() {
            ZeroCase::None => tensordot_into(self, &problem, &a_view, &b_view, out.view_mut()),
            ZeroCase::OutputEmpty => Ok(()),
            ZeroCase::Zerofill => fill_zeros(self, out.view_mut()),
        }
    }
}

/// Mixed dtypes: cast each operand to the promoted type (no copy when it
/// already is `TC`) and run the same-dtype engine step.
impl<TA, TB, TC, DA, DB, DC> DeviceExtTensordotAPI<TA, TB, TC, DA, DB, DC> for DeviceCuda
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
    TA: CudaDType + DTypePromoteAPI<TB, Res = TC> + DTypeCastAPI<TC>,
    TB: CudaDType + DTypeCastAPI<TC>,
    TC: CutensorDType,
    TC::Scalar: num::One,
{
    fn ext_tensordot(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<DC>,
        a: &CudaBuffer<TA>,
        la: &Layout<DA>,
        b: &CudaBuffer<TB>,
        lb: &Layout<DB>,
        axes_a: &[isize],
        axes_b: &[isize],
    ) -> Result<()> {
        let a_view = buffer_view(a, la, self)?;
        let b_view = buffer_view(b, lb, self)?;
        let a_cow = a_view.astype::<TC>();
        let b_cow = b_view.astype::<TC>();
        let a_pre = a_cow.view();
        let b_pre = b_cow.view();
        let problem = tensordot_problem(&a_pre, &b_pre, (axes_a.to_vec(), axes_b.to_vec()))?;
        // SAFETY: same alias as the same-dtype impl above.
        let c_t: &mut CudaBuffer<TC> =
            unsafe { &mut *((c as *mut CudaBuffer<MaybeUninit<TC>>).cast::<CudaBuffer<TC>>()) };
        let mut out = TensorBase::new_f(Storage::new(DataMut::from(c_t), self.clone()), layout_to_dyn(lc)?)?;
        match problem.zero_case() {
            ZeroCase::None => tensordot_into(self, &problem, &a_pre, &b_pre, out.view_mut()),
            ZeroCase::OutputEmpty => Ok(()),
            ZeroCase::Zerofill => fill_zeros(self, out.view_mut()),
        }
    }
}

/// A validated dynamic view over one buffer, for the device impls.
fn buffer_view<'a, T: CudaDType, D>(
    buf: &'a CudaBuffer<T>,
    lay: &Layout<D>,
    dev: &DeviceCuda,
) -> Result<TensorView<'a, T, DeviceCuda, IxD>>
where
    D: DimAPI,
{
    TensorBase::new_f(Storage::new(DataRef::from(buf), dev.clone()), layout_to_dyn(lay)?)
}

fn layout_to_dyn<D: DimAPI>(lay: &Layout<D>) -> Result<Layout<IxD>> {
    Layout::<IxD>::new(lay.shape().as_ref().to_vec(), lay.stride().as_ref().to_vec(), lay.offset())
}

/* #endregion */
