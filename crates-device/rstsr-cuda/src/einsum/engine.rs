//! The step executor: run one contraction step through the `cutensor_wrap`
//! one-shots, with the retry ladder and the trace line.
//!
//! Three families, chosen by the step's label sets:
//! - **contract** — two operands; every input label absent from the step output is summed (Hadamard
//!   = none summed, outer = no shared label, A-only labels = contracted);
//! - **reduce** — one operand whose label set has the output's as a subset (`OP_ADD` over the
//!   dropped labels);
//! - **permute** — one operand with the output's label set (a reorder, an identity copy, or a
//!   broadcast-up through extent-1 axes).
//!
//! Every step is the overwrite form (`beta = 0`, `c = None`). The retry
//! ladder is shared: the resolved descriptor, then the strict one when they
//! differ (a descriptor the hardware declines at plan), then a materialized
//! retry when a stride-0 broadcast input was declined (an old cuTENSOR
//! rejects it at the descriptor). Bounded at three attempts; a decline that
//! survives them is returned.

use crate::cutensor_wrap::CutensorDType;
use crate::einsum::cache;
use crate::einsum::flags::CutensorComputeMode;
use crate::einsum::parse::{OperandPlan, Problem};
use crate::einsum::path;
use crate::einsum::tensordot::view_with_layout;
use crate::prelude_dev::*;
use cudarc::cutensor::sys;
use std::collections::BTreeSet;

/// Run a whole contraction path: the steps in order, each through
/// [`run_step`], with fresh contiguous intermediates in the step's subscript
/// order and the final step writing `out` directly.
pub(crate) fn run_plan<T>(
    dev: &DeviceCuda,
    problem: &Problem,
    steps: &[path::Step],
    operands: &[TensorView<'_, T, DeviceCuda, IxD>],
    mut out: TensorViewMut<'_, T, DeviceCuda, IxD>,
) -> Result<()>
where
    T: CutensorDType + CutensorComputeMode,
    T::Scalar: num::One,
{
    let flags = dev.flags();
    let desc = <T as CutensorComputeMode>::cutensor_descriptor(<T as CutensorComputeMode>::cutensor_mode(&flags))?;
    let strict = <T as CutensorComputeMode>::cutensor_strict()?;
    let mode_name = format!("{:?}", <T as CutensorComputeMode>::cutensor_mode(&flags));

    /// One pending operand of the path: a user view, or an owned
    /// intermediate.
    enum Slot<'a, 'b, X: CutensorDType> {
        User(&'a TensorView<'b, X, DeviceCuda, IxD>),
        Temp(Tensor<X, DeviceCuda, IxD>),
    }

    rstsr_assert!(!steps.is_empty(), RuntimeError, "cuda einsum: a contraction path has no steps")?;
    let mut slots: Vec<Slot<'_, '_, T>> = operands.iter().map(Slot::User).collect();
    for (cnum, step) in steps.iter().enumerate() {
        let last = cnum + 1 == steps.len();

        // Remove the consumed operands: `indices` are ascending, so remove
        // right-to-left (the removals shift the list), then restore the
        // ascending order. The subscript terms are ascending as well.
        let mut taken: Vec<Slot<'_, '_, T>> = Vec::with_capacity(step.operand_indices.len());
        for &i in step.operand_indices.iter().rev() {
            rstsr_assert!(i < slots.len(), RuntimeError, "cuda einsum: path operand index out of range")?;
            taken.push(slots.remove(i));
        }
        taken.reverse();
        let n = taken.len();
        rstsr_assert_eq!(
            n,
            step.inputs.len(),
            RuntimeError,
            "cuda einsum: path step '{}' has {} terms but {} operands",
            step.inputs.join(","),
            step.inputs.len(),
            n
        )?;
        // opt-einsum-path emits pairwise steps (and at most one single-operand
        // finish); anything wider would be silently served from views[0].
        rstsr_assert!(n <= 2, RuntimeError, "cuda einsum: a step with {n} operands is not servable")?;

        // Views over the taken slots (they live while the step runs).
        let raw_views: Vec<TensorView<'_, T, DeviceCuda, IxD>> = taken
            .iter()
            .map(|s| match s {
                Slot::User(v) => v.view(),
                Slot::Temp(t) => t.view(),
            })
            .collect();

        let modes_d: Vec<i32> = step.output.chars().map(|c| problem.mode(c)).collect();
        let target_shape: Vec<usize> = step.output.chars().map(|c| problem.sizes[&c]).collect();

        // Term `i` pairs with `raw_views[i]` (both ascending); each operand
        // then carries its prepared layout (diagonal, broadcast).
        let mut plans: Vec<OperandPlan> = Vec::with_capacity(n);
        for i in 0..n {
            plans.push(crate::einsum::parse::plan_operand(&step.inputs[i], raw_views[i].layout(), problem)?);
        }
        let views: Vec<TensorView<'_, T, DeviceCuda, IxD>> = raw_views
            .iter()
            .zip(plans.iter())
            .map(|(v, p)| view_with_layout(v, p.layout.clone()))
            .collect::<Result<Vec<_>>>()?;

        if last {
            let family = if n == 2 {
                Family::Contract
            } else {
                let in_set: BTreeSet<char> = step.inputs[0].chars().collect();
                let out_set: BTreeSet<char> = step.output.chars().collect();
                rstsr_assert!(
                    out_set.is_subset(&in_set),
                    InvalidValue,
                    "cuda einsum: step '{}' output has labels absent from its operand",
                    step.inputs[0]
                )?;
                if in_set == out_set {
                    Family::Permute
                } else {
                    Family::Reduce
                }
            };
            match family {
                Family::Contract => run_step::<T>(
                    dev,
                    family,
                    &views[0],
                    &plans[0],
                    Some((&views[1], &plans[1])),
                    &mut out,
                    &modes_d,
                    &mode_name,
                    desc,
                    strict,
                )?,
                _ => run_step::<T>(
                    dev, family, &views[0], &plans[0], None, &mut out, &modes_d, &mode_name, desc, strict,
                )?,
            }
            return Ok(());
        }

        // An intermediate: fresh and contiguous in the step's subscript order.
        let mut temp = alloc_contig::<T>(dev, &target_shape)?;
        {
            let mut target = temp.view_mut();
            if n == 2 {
                run_step::<T>(
                    dev,
                    Family::Contract,
                    &views[0],
                    &plans[0],
                    Some((&views[1], &plans[1])),
                    &mut target,
                    &modes_d,
                    &mode_name,
                    desc,
                    strict,
                )?;
            } else {
                let in_set: BTreeSet<char> = step.inputs[0].chars().collect();
                let out_set: BTreeSet<char> = step.output.chars().collect();
                let family = if in_set == out_set { Family::Permute } else { Family::Reduce };
                run_step::<T>(
                    dev,
                    family,
                    &views[0],
                    &plans[0],
                    None,
                    &mut target,
                    &modes_d,
                    &mode_name,
                    desc,
                    strict,
                )?;
            }
        }
        slots.push(Slot::Temp(temp));
    }
    // The last step returns; a path with only intermediate steps cannot exist.
    unreachable!("cuda einsum: the path's last step writes the output")
}

/// The family of one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Contract,
    Reduce,
    Permute,
}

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

/// One attempt of a step: the cached plan execute (created on a miss),
/// overwrite form.
fn attempt<T>(
    dev: &DeviceCuda,
    family: Family,
    subscripts: &str,
    a: &TensorView<'_, T, DeviceCuda, IxD>,
    pa: &OperandPlan,
    b: Option<(&TensorView<'_, T, DeviceCuda, IxD>, &OperandPlan)>,
    d: &mut TensorViewMut<'_, T, DeviceCuda, IxD>,
    modes_d: &[i32],
    compute: sys::cutensorComputeDescriptor_t,
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    cache::execute::<T>(dev, family, subscripts, a, pa, b, d, modes_d, compute)
}

/// Run one step with the retry ladder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_step<T>(
    dev: &DeviceCuda,
    family: Family,
    a: &TensorView<'_, T, DeviceCuda, IxD>,
    pa: &OperandPlan,
    b: Option<(&TensorView<'_, T, DeviceCuda, IxD>, &OperandPlan)>,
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
    // The trace speaks in the modes the plan saw (the cache's key facts).
    let subscripts = match b {
        Some((_, pb)) => format!("{:?} x {:?} -> {:?}", pa.modes, pb.modes, modes_d),
        None => format!("{:?} -> {:?}", pa.modes, modes_d),
    };

    let mut err = attempt::<T>(dev, family, &subscripts, a, pa, b, d, modes_d, desc);
    if err.is_err() && cutensor_wrap::is_decline(err.as_ref().unwrap_err()) && desc != strict_desc {
        if trace {
            eprintln!("cuda einsum: step {subscripts} ({mode_name}) declined, retrying the strict descriptor");
        }
        err = attempt::<T>(dev, family, &subscripts, a, pa, b, d, modes_d, strict_desc);
    }
    let has_stride0 = pa.has_stride0 || b.is_some_and(|(_, pb)| pb.has_stride0);
    if err.is_err() && cutensor_wrap::is_decline(err.as_ref().unwrap_err()) && has_stride0 {
        if trace {
            eprintln!("cuda einsum: step {subscripts} declined, materializing the broadcast operands");
        }
        // The last attempt runs the strict descriptor when the resolved one
        // differs, covering a problem that needs both (a hardware-declined
        // mode and an old cuTENSOR's stride-0 refusal).
        let desc3 = if desc != strict_desc { strict_desc } else { desc };
        let a2 = materialize::<T>(dev, a)?;
        let pa2 = OperandPlan { layout: a2.layout().clone(), modes: pa.modes.clone(), has_stride0: false };
        match b {
            Some((bv, pb)) => {
                let b2 = materialize::<T>(dev, bv)?;
                let pb2 = OperandPlan { layout: b2.layout().clone(), modes: pb.modes.clone(), has_stride0: false };
                // The temporaries keep the buffers alive across the call.
                err = attempt::<T>(
                    dev,
                    family,
                    &subscripts,
                    &a2.view(),
                    &pa2,
                    Some((&b2.view(), &pb2)),
                    d,
                    modes_d,
                    desc3,
                );
            },
            None => {
                err = attempt::<T>(dev, family, &subscripts, &a2.view(), &pa2, None, d, modes_d, desc3);
            },
        }
    }
    let _ = mode_name;
    err?;
    Ok(())
}
