//! The tensor-side wrapper functions: every entry point that takes `TensorViewAPI` operands and
//! runs a whole cuTENSOR pipeline in one call, for callers that do not reuse a problem. All
//! operation families live here (contraction, trinary contraction, reduction, permutation,
//! elementwise binary/trinary), one file away from the RAII object layer.

use crate::compute_mode::{is_oom, shrink_ladder, workspace_oom_error, WorkspaceOom, WorkspacePolicy};
use crate::cutensor_wrap::descriptor::TensorDescriptor;
use crate::cutensor_wrap::dtype::CutensorDType;
use crate::cutensor_wrap::error;
use crate::cutensor_wrap::handle::CutensorHandle;
use crate::cutensor_wrap::operation::OperationDescriptor;
use crate::cutensor_wrap::plan::{Plan, PlanPreference};
use crate::cutensor_wrap::workspace::CutensorWorkspace;
use crate::prelude_dev::*;
use cudarc::cutensor::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::Arc;

/// The handle from the device's ordinal slot, or the library-unavailable error.
pub(crate) fn handle(device: &DeviceCuda) -> Result<Arc<CutensorHandle>> {
    device.ordinal_obj().cutensor().cloned().ok_or_else(error::unavailable)
}

/// Plan one one-shot call at the workspace ceiling and acquire the workspace itself.
///
/// With a caller-owned `workspace`, the plan is built at that buffer's size and the workspace is
/// a clone of it. Without one, the plan is built at the device's `workspace_policy` cap, the plan
/// names the bytes it actually needs, and the per-stream slot grows lazily to exactly that — the
/// cap is never allocated eagerly. An OOM under `WorkspaceOom::Fail` reports; under
/// `WorkspaceOom::Shrink` the plan is rebuilt at smaller budgets (down to a no-workspace plan)
/// and the shrunk plan is returned with whatever workspace fits.
pub(crate) fn plan_and_workspace(
    device: &DeviceCuda,
    handle: &Arc<CutensorHandle>,
    make_op: impl Fn() -> Result<OperationDescriptor>,
    pref: &PlanPreference,
    workspace: Option<&CutensorWorkspace>,
) -> Result<(Plan, Option<CutensorWorkspace>)> {
    if let Some(ws) = workspace {
        let op = make_op()?;
        let plan = Plan::new(handle, op, pref, ws.len() as u64)?;
        return Ok((plan, Some(ws.clone())));
    }
    let flags = device.flags();
    let cap = flags.workspace_policy.cap_bytes();
    let grow_with_headroom = matches!(flags.workspace_policy, WorkspacePolicy::Auto { .. });
    let replan = |limit: u64| -> Result<Plan> {
        let op = make_op()?;
        Plan::new(handle, op, pref, limit)
    };
    let plan = replan(cap as u64)?;
    let required = usize::try_from(plan.required_workspace())?;
    if required == 0 {
        return Ok((plan, None));
    }
    match device.stream().acquire_cutensor_workspace(required, cap, grow_with_headroom) {
        Ok(buffer) => Ok((plan, buffer.map(CutensorWorkspace::from_slot))),
        Err(err) if is_oom(&err) => match flags.workspace_oom {
            WorkspaceOom::Fail => Err(workspace_oom_error(required, flags.workspace_policy, flags.workspace_oom, err)),
            WorkspaceOom::Shrink { floor, steps } => {
                let mut last = err;
                let mut shrunk = None;
                for budget in shrink_ladder(required.min(cap), floor, steps) {
                    let replan = replan(budget as u64)?;
                    let replan_req = usize::try_from(replan.required_workspace())?;
                    if replan_req == 0 {
                        shrunk = Some((replan, None));
                        break;
                    }
                    match device.stream().acquire_cutensor_workspace(replan_req, budget, false) {
                        Ok(buffer) => {
                            shrunk = Some((replan, buffer.map(CutensorWorkspace::from_slot)));
                            break;
                        },
                        Err(err) if is_oom(&err) => last = err,
                        Err(err) => return Err(err),
                    }
                }
                match shrunk {
                    Some((plan, ws)) => Ok((plan, ws)),
                    None => Err(workspace_oom_error(required, flags.workspace_policy, flags.workspace_oom, last)),
                }
            },
        },
        Err(err) => Err(err),
    }
}

/// Execute the contraction `D = alpha * opA(A) * opB(B) + beta * C` in one call: descriptors,
/// operation, plan preference, plan and execute, all discarded afterwards.
///
/// The convenience path of [`Plan::contract`] — it pays the planning cost (20-50 us per call,
/// plus a one-time ~28 ms lazy cuBLAS initialization on the first cuBLAS-mapped problem) on
/// every call; hold a [`Plan`] when the same problem repeats. The handle comes from the device's
/// ordinal slot; the workspace defaults to the stream's slot (see [`CutensorWorkspace`]).
///
/// - `c` [`Option::None`] means **C is D**: the output pointer stands in for `C` at any `beta`
///   (in-place accumulation, `d += alpha * opA(A) * opB(B)` at `beta = 1`; two aliasing borrows are
///   not expressible in safe Rust, and cuTENSOR itself defines this form).
/// - All operands enter as views by value (`impl TensorViewAPI` / `TensorViewMutAPI`): pass
///   `t.view()` / `t.view_mut()`; an owned tensor may be moved into `a`, `b` or `c` as well.
/// - `mode_*` are cuTENSOR's raw `int32` mode labels, one per extent of the operand's layout; rank
///   0 is the empty slice.
/// - `op_a` / `op_b` are raw `cudarc` operators (`CUTENSOR_OP_CONJ` conjugates a complex operand);
///   `opC` has no parameter — cuTENSOR honours only `IDENTITY` there.
/// - `compute` is one of [`compute_desc`](crate::cutensor_wrap::compute_desc)'s descriptors.
/// - Same-dtype operands (`TA = TB = TD`) are the served path; other combinations are the library's
///   own table and decline (`NOT_SUPPORTED`) where it does not take them.
///
/// Refusals (named `InvalidValue` / `InvalidLayout` errors, never silent): negative strides,
/// zero extents, a stride-0 output, duplicate or inconsistent modes, an extent mismatch between
/// operands. Stride-0 *inputs* are passed through — cuTENSOR's runtime status is the verdict
/// (accepted from 2.6.0, `NOT_SUPPORTED` before).
#[allow(clippy::too_many_arguments)]
pub fn contract<TA, TB, TD>(
    device: &DeviceCuda,
    a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = IxD>,
    mode_a: &[i32],
    op_a: sys::cutensorOperator_t,
    b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = IxD>,
    mode_b: &[i32],
    op_b: sys::cutensorOperator_t,
    c: Option<impl TensorViewAPI<Type = TD, Backend = DeviceCuda, Dim = IxD>>,
    mut d: impl TensorViewMutAPI<Type = TD, Backend = DeviceCuda, Dim = IxD>,
    mode_d: &[i32],
    alpha: TD::Scalar,
    beta: TD::Scalar,
    compute: sys::cutensorComputeDescriptor_t,
    workspace: Option<&CutensorWorkspace>,
) -> rstsr_core::prelude_dev::Result<()>
where
    TA: CutensorDType,
    TB: CutensorDType,
    TD: CutensorDType,
{
    let (a, b, d) = (a.view(), b.view(), d.view_mut());
    let c = c.as_ref().map(|v| v.view());
    let d_view = d.view();
    let handle = handle(device)?;
    let pref = PlanPreference::new(
        &handle,
        sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
        sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
    )?;
    let make_op = || {
        let desc_d = TensorDescriptor::new::<TD>(&handle, &d_view)?;
        let desc_a = TensorDescriptor::new::<TA>(&handle, &a)?;
        let desc_b = TensorDescriptor::new::<TB>(&handle, &b)?;
        OperationDescriptor::new_contraction::<TD>(
            &handle, &desc_a, mode_a, op_a, &desc_b, mode_b, op_b, &desc_d, mode_d, &desc_d, mode_d, compute,
        )
    };
    let (plan, ws) = plan_and_workspace(device, &handle, make_op, &pref, workspace)?;
    plan.contract(device, a, b, c, d, alpha, beta, ws.as_ref())
}

/// Execute the reduction `D = alpha * opReduce(opA(A)) + beta * C` in one call: the modes of `A`
/// absent from `mode_d` are the reduced ones (`i,j->j` sums over `i`; a rank-0 `mode_d` reduces
/// everything).
///
/// - `op_reduce` is the raw `cudarc` reduction operator, passed through unchecked (`ADD`, `MUL`,
///   `MIN`, `MAX` are the 2.x set; anything else is cuTENSOR's status to report); `op_a` stays raw
///   (`CUTENSOR_OP_CONJ` conjugates first).
/// - `c` [`Option::None`] means **C is D**: in-place accumulation at any `beta`.
/// - `mode_c` has no parameter: `descC == descD` is cuTENSOR's own requirement, and `C`'s modes are
///   `D`'s.
/// - Refusals: as for [`contract`] — plus an output mode that occurs in no input.
#[allow(clippy::too_many_arguments)]
pub fn reduce<T: CutensorDType>(
    device: &DeviceCuda,
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_a: &[i32],
    op_a: sys::cutensorOperator_t,
    c: Option<impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>>,
    mut d: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_d: &[i32],
    op_reduce: sys::cutensorOperator_t,
    alpha: T::Scalar,
    beta: T::Scalar,
    compute: sys::cutensorComputeDescriptor_t,
    workspace: Option<&CutensorWorkspace>,
) -> rstsr_core::prelude_dev::Result<()> {
    let (a, d) = (a.view(), d.view_mut());
    let c = c.as_ref().map(|v| v.view());
    let d_view = d.view();
    let handle = handle(device)?;
    let pref = PlanPreference::new(
        &handle,
        sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
        sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
    )?;
    let make_op = || {
        let desc_d = TensorDescriptor::new::<T>(&handle, &d_view)?;
        let desc_a = TensorDescriptor::new::<T>(&handle, &a)?;
        OperationDescriptor::new_reduction::<T>(
            &handle, &desc_a, mode_a, op_a, &desc_d, mode_d, &desc_d, mode_d, op_reduce, compute,
        )
    };
    let (plan, ws) = plan_and_workspace(device, &handle, make_op, &pref, workspace)?;
    plan.reduce(device, a, c, d, alpha, beta, ws.as_ref())
}

/// Execute the permutation `B = alpha * opA(A)` in one call: `mode_b` is the output's label
/// order (the differing order *is* the permutation), so `mode_a` and `mode_b` must share one
/// mode set. Same-dtype path; dtype-converting permutations are cuTENSOR's table and unexplored.
/// Refusals: negative strides, zero extents, a stride-0 output, mode-set mismatches.
#[allow(clippy::too_many_arguments)]
pub fn permute<T: CutensorDType>(
    device: &DeviceCuda,
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_a: &[i32],
    op_a: sys::cutensorOperator_t,
    mut b: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_b: &[i32],
    alpha: T::Scalar,
    compute: sys::cutensorComputeDescriptor_t,
    workspace: Option<&CutensorWorkspace>,
) -> rstsr_core::prelude_dev::Result<()> {
    let (a, b) = (a.view(), b.view_mut());
    let b_view = b.view();
    let handle = handle(device)?;
    let pref = PlanPreference::new(
        &handle,
        sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
        sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
    )?;
    let make_op = || {
        let desc_b = TensorDescriptor::new::<T>(&handle, &b_view)?;
        let desc_a = TensorDescriptor::new::<T>(&handle, &a)?;
        OperationDescriptor::new_permutation::<T>(&handle, &desc_a, mode_a, op_a, &desc_b, mode_b, compute)
    };
    let (plan, ws) = plan_and_workspace(device, &handle, make_op, &pref, workspace)?;
    plan.permute(device, a, b, alpha, ws.as_ref())
}

/// Execute the elementwise binary `D = op_ac(alpha * opA(A), gamma * opC(C))` in one call —
/// `op_ac` is the *functional* join operator (`ADD`, `MUL`, `MAX`, `MIN`, ...), unlike
/// contraction's `opC`, which the wrapper pins to `IDENTITY` and does not take as a parameter.
/// Every operand shares `D`'s mode set; broadcast goes through stride-0 *views* (accepted by
/// cuTENSOR from 2.6.0).
///
/// `c` [`Option::None`] means **C is D**: in-place elementwise (`d = alpha * a + gamma * d` at
/// `op_ac = ADD`). `mode_c` has no parameter (`descC == descD` is cuTENSOR's own requirement).
#[allow(clippy::too_many_arguments)]
pub fn elementwise_binary<T: CutensorDType>(
    device: &DeviceCuda,
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_a: &[i32],
    op_a: sys::cutensorOperator_t,
    c: Option<impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>>,
    mut d: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_d: &[i32],
    op_ac: sys::cutensorOperator_t,
    alpha: T::Scalar,
    gamma: T::Scalar,
    compute: sys::cutensorComputeDescriptor_t,
    workspace: Option<&CutensorWorkspace>,
) -> rstsr_core::prelude_dev::Result<()> {
    let (a, d) = (a.view(), d.view_mut());
    let c = c.as_ref().map(|v| v.view());
    let d_view = d.view();
    let handle = handle(device)?;
    let pref = PlanPreference::new(
        &handle,
        sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
        sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
    )?;
    let make_op = || {
        let desc_d = TensorDescriptor::new::<T>(&handle, &d_view)?;
        let desc_a = TensorDescriptor::new::<T>(&handle, &a)?;
        OperationDescriptor::new_elementwise_binary::<T>(
            &handle, &desc_a, mode_a, op_a, &desc_d, mode_d, &desc_d, mode_d, op_ac, compute,
        )
    };
    let (plan, ws) = plan_and_workspace(device, &handle, make_op, &pref, workspace)?;
    plan.elementwise_binary(device, a, c, d, alpha, gamma, ws.as_ref())
}

/// Execute the elementwise trinary
/// `D = op_abc(op_ab(alpha * opA(A), beta * opB(B)), gamma * opC(C))` in one call: `op_ab`
/// joins `A` and `B`, `op_abc` joins that with `C`. Every operand shares `D`'s mode set.
///
/// `c` [`Option::None`] means **C is D**: in-place trinary (`d += a + b` at `op_ab = op_abc =
/// ADD`, `alpha = beta = gamma = 1`). `mode_c` has no parameter (`descC == descD` is cuTENSOR's
/// own requirement).
#[allow(clippy::too_many_arguments)]
pub fn elementwise_trinary<T: CutensorDType>(
    device: &DeviceCuda,
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_a: &[i32],
    op_a: sys::cutensorOperator_t,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_b: &[i32],
    op_b: sys::cutensorOperator_t,
    c: Option<impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>>,
    mut d: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_d: &[i32],
    op_ab: sys::cutensorOperator_t,
    op_abc: sys::cutensorOperator_t,
    alpha: T::Scalar,
    beta: T::Scalar,
    gamma: T::Scalar,
    compute: sys::cutensorComputeDescriptor_t,
    workspace: Option<&CutensorWorkspace>,
) -> rstsr_core::prelude_dev::Result<()> {
    let (a, b, d) = (a.view(), b.view(), d.view_mut());
    let c = c.as_ref().map(|v| v.view());
    let d_view = d.view();
    let handle = handle(device)?;
    let pref = PlanPreference::new(
        &handle,
        sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
        sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
    )?;
    let make_op = || {
        let desc_d = TensorDescriptor::new::<T>(&handle, &d_view)?;
        let desc_a = TensorDescriptor::new::<T>(&handle, &a)?;
        let desc_b = TensorDescriptor::new::<T>(&handle, &b)?;
        OperationDescriptor::new_elementwise_trinary::<T>(
            &handle, &desc_a, mode_a, op_a, &desc_b, mode_b, op_b, &desc_d, mode_d, &desc_d, mode_d, op_ab, op_abc,
            compute,
        )
    };
    let (plan, ws) = plan_and_workspace(device, &handle, make_op, &pref, workspace)?;
    plan.elementwise_trinary(device, a, b, c, d, alpha, beta, gamma, ws.as_ref())
}

/// Execute the trinary contraction `E = alpha * opA(A) * opB(B) * opC(C) + beta * opD(D)` in
/// one call: three contracted inputs accumulated with `D`. The contraction analog of the other
/// families' `c: None`: `d` [`Option::None`] means **D is E** (in-place
/// `e += alpha * a * b * c` at `beta = 1`); `mode_d` has no parameter (`descD == descE` is
/// cuTENSOR's own requirement).
///
/// Gated: requires libcutensor >= 2.1.1 (older libraries decline with `UnImplemented`). Some
/// dtype rows need Ampere+; cuTENSOR declines those itself at plan. `opD` is pinned to
/// `IDENTITY` — see [`contract`] for the pinned-operator policy.
#[allow(clippy::too_many_arguments)]
pub fn contract_trinary<T: CutensorDType>(
    device: &DeviceCuda,
    a: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_a: &[i32],
    op_a: sys::cutensorOperator_t,
    b: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_b: &[i32],
    op_b: sys::cutensorOperator_t,
    c: impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_c: &[i32],
    op_c: sys::cutensorOperator_t,
    d: Option<impl TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>>,
    mut e: impl TensorViewMutAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    mode_e: &[i32],
    alpha: T::Scalar,
    beta: T::Scalar,
    compute: sys::cutensorComputeDescriptor_t,
    workspace: Option<&CutensorWorkspace>,
) -> rstsr_core::prelude_dev::Result<()> {
    let (a, b, c, e) = (a.view(), b.view(), c.view(), e.view_mut());
    let d = d.as_ref().map(|v| v.view());
    let e_view = e.view();
    let handle = handle(device)?;
    let pref = PlanPreference::new(
        &handle,
        sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
        sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
    )?;
    let make_op = || {
        let desc_e = TensorDescriptor::new::<T>(&handle, &e_view)?;
        let desc_a = TensorDescriptor::new::<T>(&handle, &a)?;
        let desc_b = TensorDescriptor::new::<T>(&handle, &b)?;
        let desc_c = TensorDescriptor::new::<T>(&handle, &c)?;
        OperationDescriptor::new_contraction_trinary::<T>(
            &handle, &desc_a, mode_a, op_a, &desc_b, mode_b, op_b, &desc_c, mode_c, op_c, &desc_e, mode_e, &desc_e,
            mode_e, compute,
        )
    };
    let (plan, ws) = plan_and_workspace(device, &handle, make_op, &pref, workspace)?;
    plan.contract_trinary(device, a, b, c, d, e, alpha, beta, ws.as_ref())
}
