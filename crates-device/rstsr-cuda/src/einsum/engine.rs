//! The step executor: run one contraction step through the `cutensor_wrap`
//! one-shots, with the retry ladder and the trace line.
//!
//! A step is a two-operand contraction (`contract`, every input label absent
//! from the step output is summed: Hadamard = none, outer = no shared label,
//! A-only labels = contracted). The single-operand families (reduction,
//! permutation) join in the einsum batch; `tensordot` uses this step only.

use crate::cutensor_wrap::{self, CutensorDType};
use crate::einsum::parse::OperandPlan;
use crate::prelude_dev::*;
use cudarc::cutensor::sys;
use std::time::Instant;

/// A fresh contiguous tensor of `shape` (uninitialized; the caller fills it
/// entirely before any read).
pub(crate) fn alloc_contig<T: CutensorDType>(dev: &DeviceCuda, shape: &[usize]) -> Result<Tensor<T, DeviceCuda, IxD>> {
    let n: usize = shape.iter().product();
    // SAFETY: uninitialized storage; every caller fills it (an overwrite
    // step at `beta = 0`, an assign, a zeros fill) before reading.
    let storage = unsafe { DeviceCreationAnyAPI::<T>::empty_impl(dev, n)? };
    Tensor::new_f(storage, contig_layout(shape)?)
}

/// The row-major contiguous layout of `shape`.
pub(crate) fn contig_layout(shape: &[usize]) -> Result<Layout<IxD>> {
    let mut strides = vec![1_isize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as isize;
    }
    Layout::<IxD>::new(shape.to_vec(), strides, 0)
}

/// A contiguous copy of `view` (the stride-0 materialization of the retry
/// ladder; the strided-assign kernel reads broadcast sources).
pub(crate) fn materialize<T: CutensorDType>(
    dev: &DeviceCuda,
    view: &TensorView<'_, T, DeviceCuda, IxD>,
) -> Result<Tensor<T, DeviceCuda, IxD>> {
    let mut temp = alloc_contig::<T>(dev, view.shape().as_ref())?;
    temp.assign_f(view)?;
    Ok(temp)
}

/// One attempt of the two-operand contraction step
/// `D = alpha * opA(A) * opB(B)` (overwrite, `beta = 0`, `c = None`): the
/// wrap one-shot with the operands' prepared layouts and mode labels.
fn contract_attempt<T>(
    dev: &DeviceCuda,
    a: &TensorView<'_, T, DeviceCuda, IxD>,
    pa: &OperandPlan,
    b: &TensorView<'_, T, DeviceCuda, IxD>,
    pb: &OperandPlan,
    d: &mut TensorViewMut<'_, T, DeviceCuda, IxD>,
    modes_d: &[i32],
    compute: sys::cutensorComputeDescriptor_t,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    let ident = sys::cutensorOperator_t::CUTENSOR_OP_IDENTITY;
    let one = <T::Scalar as num::One>::one();
    let zero = <T::Scalar as num::Zero>::zero();
    cutensor_wrap::contract::<T, T, T>(
        dev,
        a,
        &pa.modes,
        ident,
        b,
        &pb.modes,
        ident,
        None::<TensorView<'_, T, DeviceCuda, IxD>>,
        d.view_mut(),
        modes_d,
        one,
        zero,
        compute,
        None,
    )
}

/// The two-operand contraction step with the retry ladder: the resolved
/// descriptor first, then the strict one when they differ (a descriptor the
/// hardware declines at plan), then a materialized retry when a stride-0
/// broadcast input was declined (an old cuTENSOR rejects it at the
/// descriptor). Bounded at three attempts; a decline that survives them is
/// returned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contract_step<T>(
    dev: &DeviceCuda,
    a: &TensorView<'_, T, DeviceCuda, IxD>,
    pa: &OperandPlan,
    b: &TensorView<'_, T, DeviceCuda, IxD>,
    pb: &OperandPlan,
    d: &mut TensorViewMut<'_, T, DeviceCuda, IxD>,
    modes_d: &[i32],
    mode_name: &str,
    desc: sys::cutensorComputeDescriptor_t,
    strict_desc: sys::cutensorComputeDescriptor_t,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    let trace = dev.flags().trace_einsum;
    let t0 = Instant::now();
    let subscripts = format!("{:?} x {:?} -> {:?}", pa.modes, pb.modes, modes_d);

    let mut err = contract_attempt::<T>(dev, a, pa, b, pb, d, modes_d, desc);
    if err.is_err() && cutensor_wrap::is_decline(err.as_ref().unwrap_err()) && desc != strict_desc {
        if trace {
            eprintln!("cuda einsum: step {subscripts} ({mode_name}) declined, retrying the strict descriptor");
        }
        err = contract_attempt::<T>(dev, a, pa, b, pb, d, modes_d, strict_desc);
    }
    if err.is_err() && cutensor_wrap::is_decline(err.as_ref().unwrap_err()) && (pa.has_stride0 || pb.has_stride0) {
        if trace {
            eprintln!("cuda einsum: step {subscripts} declined, materializing the broadcast operands");
        }
        let a2 = materialize::<T>(dev, a)?;
        let b2 = materialize::<T>(dev, b)?;
        let pa2 = OperandPlan { layout: a2.layout().clone(), modes: pa.modes.clone(), has_stride0: false };
        let pb2 = OperandPlan { layout: b2.layout().clone(), modes: pb.modes.clone(), has_stride0: false };
        // The temporaries keep the buffers alive across the call.
        err = contract_attempt::<T>(dev, &a2.view(), &pa2, &b2.view(), &pb2, d, modes_d, desc);
    }
    err?;
    if trace {
        eprintln!(
            "cuda einsum: step {subscripts} [contract {mode_name} {} {:?} x {:?} -> {:?}] ok in {:?}",
            core::any::type_name::<T>(),
            a.shape().as_slice(),
            b.shape().as_slice(),
            d.shape().as_slice(),
            t0.elapsed()
        );
    }
    Ok(())
}
