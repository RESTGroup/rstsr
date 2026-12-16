//! The step executor: run one contraction step through the `cutensor_wrap`
//! one-shots, with the compute rule walk and the trace line.
//!
//! Four families, chosen by the step's operand count and label sets:
//! - **contract** — two operands; every input label absent from the step output is summed (Hadamard
//!   = none summed, outer = no shared label, A-only labels = contracted);
//! - **trinary** — three operands in one cuTENSOR call (`cutensorContractTrinary`, libcutensor >=
//!   2.1.1); the labels absent from the step output are summed, pairwise or singly;
//! - **reduce** — one operand whose label set has the output's as a subset (`OP_ADD` over the
//!   dropped labels);
//! - **permute** — one operand with the output's label set (a reorder, an identity copy, or a
//!   broadcast-up through extent-1 axes).
//!
//! A pairwise path (`opt-einsum-path`'s optimizers) never gives a trinary step; `optimize =
//! false` (`NoOptimize`) gives one step of all operands, served as a contraction (two), a
//! trinary (three) or refused (four or more).
//!
//! Every step is the overwrite form (`beta = 0`, `c = None`). The compute policy of each step is
//! the device's `compute_fallback` rule list: the gate in [`super::flags`] names the descriptor
//! per rule and the executor resolves it; a decline (a missing symbol, a refused policy, a plan
//! the library declines) makes the rule not fit and the list advances — never a silent downgrade
//! to the strict descriptor. The one retry inside a rule is the stride-0 materialization (a
//! layout retry; the descriptor stays the rule's own). A rule list exhausted without a serving
//! rule raises.

use crate::backend::BACKEND_LOWER as backend;
use crate::compute_mode::{resolve_rules_for_output, rule_label, ComputePolicy, OutputType};
use crate::cutensor_wrap::CutensorDType;
use crate::einsum::cache;
use crate::einsum::flags::{cutensor_controls, CutensorAsk};
use crate::einsum::parse::{OperandPlan, Problem};
use crate::einsum::path;
use crate::einsum::tensordot::view_with_layout;
use crate::prelude_dev::*;
use cudarc::cutensor::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::collections::BTreeSet;

/// One step's prepared operands: the view over the prepared layout, paired with its plan.
type Operands<'v, 'p, T> = Vec<(&'v TensorView<'v, T, DeviceCuda, IxD>, &'p OperandPlan)>;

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
    T: CutensorDType,
    T::Scalar: num::One,
{
    /// One pending operand of the path: a user view, or an owned
    /// intermediate.
    // both variants are used as they are; boxing `Temp` would allocate once per step
    #[allow(clippy::large_enum_variant)]
    enum Slot<'a, 'b, X: CutensorDType> {
        User(&'a TensorView<'b, X, DeviceCuda, IxD>),
        Temp(Tensor<X, DeviceCuda, IxD>),
    }

    rstsr_assert!(!steps.is_empty(), RuntimeError, "{backend} einsum: a contraction path has no steps")?;
    let mut slots: Vec<Slot<'_, '_, T>> = operands.iter().map(Slot::User).collect();
    for (cnum, step) in steps.iter().enumerate() {
        let last = cnum + 1 == steps.len();

        // Remove the consumed operands: `indices` are ascending, so remove
        // right-to-left (the removals shift the list), then restore the
        // ascending order. The subscript terms are ascending as well.
        let mut taken: Vec<Slot<'_, '_, T>> = Vec::with_capacity(step.operand_indices.len());
        for &i in step.operand_indices.iter().rev() {
            rstsr_assert!(i < slots.len(), RuntimeError, "{backend} einsum: path operand index out of range")?;
            taken.push(slots.remove(i));
        }
        taken.reverse();
        let n = taken.len();
        rstsr_assert_eq!(
            n,
            step.inputs.len(),
            RuntimeError,
            "{backend} einsum: path step '{}' has {} terms but {} operands",
            step.inputs.join(","),
            step.inputs.len(),
            n
        )?;
        // One, two or three operands per step (a pairwise path, or the
        // trinary of a `NoOptimize` path); a wider step is refused.
        rstsr_assert!(
            n <= 3,
            RuntimeError,
            "{backend} einsum: a step with {n} operands is not servable (at most three: a pairwise step or one trinary contraction)"
        )?;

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
        let ops: Operands<'_, '_, T> = views.iter().zip(plans.iter()).collect();

        let family = family_of(n, &step.inputs[0], &step.output)?;
        if last {
            run_step::<T>(dev, family, &ops, &mut out, &modes_d)?;
            return Ok(());
        }

        // An intermediate: fresh and contiguous in the step's subscript order.
        let mut temp = alloc_contig::<T>(dev, &target_shape)?;
        run_step::<T>(dev, family, &ops, &mut temp.view_mut(), &modes_d)?;
        slots.push(Slot::Temp(temp));
    }
    // The last step returns; a path with only intermediate steps cannot exist.
    unreachable!("{backend} einsum: the path's last step writes the output")
}

/// The family of one step: by its operand count, and for one operand by its label sets.
fn family_of(n: usize, input: &str, output: &str) -> Result<Family> {
    match n {
        2 => Ok(Family::Contract),
        3 => Ok(Family::Trinary),
        1 => {
            let in_set: BTreeSet<char> = input.chars().collect();
            let out_set: BTreeSet<char> = output.chars().collect();
            rstsr_assert!(
                out_set.is_subset(&in_set),
                InvalidValue,
                "{backend} einsum: step '{input}->{output}' has output labels absent from its operand"
            )?;
            Ok(if in_set == out_set { Family::Permute } else { Family::Reduce })
        },
        _ => Err(rstsr_error!(
            RuntimeError,
            "{backend} einsum: a step with {n} operands is not servable (at most three: a pairwise step or one trinary contraction)"
        )),
    }
}

/// The family of one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Contract,
    Trinary,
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
    Tensor::new_f(storage, contig_layout(dev, shape))
}

/// The contiguous layout of `shape` in the device's default order.
pub(crate) fn contig_layout(dev: &DeviceCuda, shape: &[usize]) -> Layout<IxD> {
    shape.to_vec().new_contig(None, dev.default_order())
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
/// overwrite form. Returns `Ok(true)` if the step ran, or `Ok(false)` when
/// `require_nonzero_workspace` rejected a zero-workspace native fallback
/// before enqueuing.
#[allow(clippy::too_many_arguments)]
fn attempt<T>(
    dev: &DeviceCuda,
    family: Family,
    subscripts: &str,
    ops: &Operands<'_, '_, T>,
    d: &mut TensorViewMut<'_, T, DeviceCuda, IxD>,
    modes_d: &[i32],
    compute: sys::cutensorComputeDescriptor_t,
    require_nonzero_workspace: bool,
) -> Result<bool>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    cache::execute::<T>(dev, family, subscripts, ops, d, modes_d, compute, require_nonzero_workspace)
}

/// Run one step through the device's compute rule list: the gate names the
/// descriptor per rule, the executor resolves it, and a decline makes the
/// list advance. The stride-0 materialization retry is a layout retry and
/// keeps the rule's own descriptor.
pub(crate) fn run_step<T>(
    dev: &DeviceCuda,
    family: Family,
    ops: &Operands<'_, '_, T>,
    d: &mut TensorViewMut<'_, T, DeviceCuda, IxD>,
    modes_d: &[i32],
) -> Result<()>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    let flags = dev.flags();
    let trace = flags.trace_einsum;
    let output = OutputType::of_type_f::<T>()?;
    let rules = resolve_rules_for_output(Some(output), &flags.compute_fallback, None, output.name())?;
    let cc = dev.compute_capability_f()?;
    // The trace speaks in the modes the plan saw (the cache's key facts).
    let subscripts = format!(
        "{} -> {:?}",
        ops.iter().map(|(_, p)| format!("{:?}", p.modes)).collect::<Vec<_>>().join(" x "),
        modes_d
    );

    let mut reasons: Vec<String> = Vec::new();
    for rule in &rules {
        let label = rule_label(rule.rule_index);
        let does_not_fit = |reasons: &mut Vec<String>, why: String| {
            if trace {
                eprintln!("{backend} einsum: rule {label} ({}) does not fit: {why}", rule.mode);
            }
            reasons.push(format!("{label}: {why}"));
        };
        let desc = match cutensor_controls(output, rule.mode, &flags, cc) {
            CutensorAsk::No(why) => {
                does_not_fit(&mut reasons, why.to_string());
                continue;
            },
            CutensorAsk::Run(desc) => match desc.resolve() {
                Ok(desc) => desc,
                Err(err) => {
                    does_not_fit(&mut reasons, format!("{err}"));
                    continue;
                },
            },
        };
        let require_ws = rule.mode.policy == ComputePolicy::Emulated;
        let mut err = attempt::<T>(dev, family, &subscripts, ops, d, modes_d, desc, require_ws);
        // a layout retry: the descriptor stays the rule's own
        if err.is_err()
            && cutensor_wrap::is_decline(err.as_ref().unwrap_err())
            && ops.iter().any(|(_, p)| p.has_stride0)
        {
            if trace {
                eprintln!("{backend} einsum: step {subscripts} declined, materializing the broadcast operands");
            }
            let temps: Vec<Tensor<T, DeviceCuda, IxD>> =
                ops.iter().map(|(v, _)| materialize::<T>(dev, v)).collect::<Result<_>>()?;
            let plans2: Vec<OperandPlan> = ops
                .iter()
                .zip(temps.iter())
                .map(|((_, p), t)| OperandPlan {
                    layout: t.layout().clone(),
                    modes: p.modes.clone(),
                    has_stride0: false,
                })
                .collect();
            let views2: Vec<TensorView<'_, T, DeviceCuda, IxD>> = temps.iter().map(|t| t.view()).collect();
            let ops2: Operands<'_, '_, T> = views2.iter().zip(plans2.iter()).collect();
            err = attempt::<T>(dev, family, &subscripts, &ops2, d, modes_d, desc, require_ws);
        }
        match err {
            // the emulation's proof is the plan: a zero-workspace plan is native 64F (nothing
            // enqueued)
            Ok(false) => {
                does_not_fit(
                    &mut reasons,
                    format!("{} fell back to native 64F at this workspace cap", crate::backend::TENSOR),
                );
            },
            Ok(true) => return Ok(()),
            Err(err) if cutensor_wrap::is_decline(&err) => {
                does_not_fit(&mut reasons, format!("{} declined at plan: {err}", crate::backend::TENSOR));
            },
            Err(err) => return Err(err),
        }
    }
    rstsr_raise!(
        UnImplemented,
        "{backend} einsum: step '{subscripts}' with a {} output has no serving compute rule (attempted: {}); append \
         ComputePolicy::Effective to the compute_fallback rules to run with library-default arithmetic",
        output.name(),
        reasons.join("; ")
    )?
}
