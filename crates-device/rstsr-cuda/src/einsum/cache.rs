//! The per-ordinal plan cache of the einsum engine: keyed [`Plan`] objects,
//! built on the wrapper's object layer, executed against new buffers.
//!
//! A step's plan depends only on (family, dtype, operand extent / stride /
//! mode facts, output modes, compute descriptor, workspace budget) — not on
//! the buffers — so one plan serves every buffer of a shape. Descriptors are
//! declared at `size_of::<T>()` alignment (the element size floor), which the
//! wrapper's execute-time re-validation honors for any buffer offset. A key
//! that collides with a different problem is impossible by construction: the
//! facts *are* the planned problem.
//!
//! The cache holds up to `CAP` (256) plans per ordinal; on overflow it
//! is cleared (plans held elsewhere keep executing through their `Arc`).
//! Planning costs 20-50 us per new problem and a hit is the ~2 us execute.

use crate::backend::BACKEND_LOWER as backend;
use crate::compute_mode::{is_oom, shrink_ladder, workspace_oom_error, WorkspaceOom};
use crate::cutensor_wrap::dtype::CutensorDType;
use crate::cutensor_wrap::one_shot;
use crate::cutensor_wrap::operation::OperationDescriptor;
use crate::cutensor_wrap::plan::{Plan, PlanPreference};
use crate::cutensor_wrap::workspace::CutensorWorkspace;
use crate::cutensor_wrap::TensorDescriptor;
use crate::einsum::engine::Family;
use crate::einsum::flags::descriptor_name;
use crate::einsum::parse::OperandPlan;
use crate::prelude_dev::*;
use cudarc::cutensor::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The cache key of one step's plan: everything the planner sees.
#[derive(Hash, PartialEq, Eq, Clone, Debug)]
struct PlanKey {
    family: u8,
    dtype: sys::cudaDataType_t,
    /// Per operand, in order: (extent, stride, modes); the output's facts
    /// last.
    operands: Vec<(Vec<usize>, Vec<isize>, Vec<i32>)>,
    /// The compute descriptor's identity (the address of the library's
    /// exported constant, stable per process).
    compute: usize,
    workspace_limit: u64,
}

/// The per-ordinal plan cache.
pub(crate) struct PlanCache {
    map: Mutex<HashMap<PlanKey, Arc<Plan>>>,
}

impl PlanCache {
    pub(crate) fn new() -> Self {
        Self { map: Mutex::new(HashMap::new()) }
    }

    /// `(plan, was_a_hit)`; the flag drives the trace's planning time.
    fn get_or_create(&self, key: PlanKey, create: impl FnOnce() -> Result<Arc<Plan>>) -> Result<(Arc<Plan>, bool)> {
        let mut map = self.map.lock().expect("plan cache lock");
        if let Some(plan) = map.get(&key) {
            return Ok((plan.clone(), true));
        }
        let plan = create()?;
        if map.len() >= CAP {
            map.clear();
        }
        map.insert(key, plan.clone());
        Ok((plan, false))
    }
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The cache holds this many plans per ordinal before a clear.
const CAP: usize = 256;

/// Execute one step through the cached plan: a hit is the execute only; a
/// miss builds the descriptors (declared at the element-size alignment), the
/// operation, the preference and the plan, and inserts it.
///
/// The plan is looked up (keyed at the `workspace_policy` cap) before any
/// workspace buffer is acquired; the per-stream slot then grows lazily to
/// exactly what the plan requires. Under a workspace OOM with
/// `WorkspaceOom::Shrink`, the ladder replans at smaller caps through the
/// same cache and retries the slot at each budget.
///
/// The signatures follow the wrap's one-shots (the engine's constants: the
/// operators are `IDENTITY` / `ADD`, `alpha = 1`, `beta = 0`, `c = None`).
/// `ops` carries the step's one, two or three prepared operands.
///
/// When `require_nonzero_workspace` is true (an `Emulated` rule), a plan whose
/// required workspace is `0` indicates cuTENSOR fell back to native arithmetic;
/// this function returns `Ok(false)` **before** enqueuing so `d` is untouched.
/// Otherwise it enqueues the step and returns `Ok(true)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute<T>(
    dev: &DeviceCuda,
    family: Family,
    subscripts: &str,
    ops: &[(&TensorView<'_, T, DeviceCuda, IxD>, &OperandPlan)],
    d: &mut TensorViewMut<'_, T, DeviceCuda, IxD>,
    modes_d: &[i32],
    compute: sys::cutensorComputeDescriptor_t,
    require_nonzero_workspace: bool,
) -> Result<bool>
where
    T: CutensorDType,
    T::Scalar: num::One,
{
    let trace = dev.flags().trace_einsum;
    let t0 = Instant::now();
    let flags = dev.flags();
    let cap = flags.workspace_policy.cap_bytes();
    let grow_with_headroom = matches!(flags.workspace_policy, WorkspacePolicy::Auto { .. });
    let handle = one_shot::handle(dev)?;
    let cache = dev.ordinal_obj().einsum_plan_cache();
    let (plan, ws, hit, planned_in) = {
        let make_key = |limit: u64| -> PlanKey {
            let mut key = PlanKey {
                family: match family {
                    Family::Contract => 0,
                    Family::Trinary => 3,
                    Family::Reduce => 1,
                    Family::Permute => 2,
                },
                dtype: T::DATA_TYPE,
                operands: Vec::with_capacity(4),
                compute: compute as usize,
                workspace_limit: limit,
            };
            for (_, p) in ops {
                key.operands.push((p.layout.shape().to_vec(), p.layout.stride().to_vec(), p.modes.clone()));
            }
            key.operands.push((d.shape().to_vec(), d.stride().to_vec(), modes_d.to_vec()));
            key
        };
        let make_plan = |limit: u64| -> Result<(Arc<Plan>, bool)> {
            cache.get_or_create(make_key(limit), || {
                let d_view = d.view();
                let alignment = core::mem::size_of::<T>() as u32;
                let desc_d = TensorDescriptor::with_alignment::<T>(&handle, &d_view, alignment)?;
                let desc_a = TensorDescriptor::with_alignment::<T>(&handle, ops[0].0, alignment)?;
                let pref = PlanPreference::new(
                    &handle,
                    sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
                    sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
                )?;
                let ident = sys::cutensorOperator_t::CUTENSOR_OP_IDENTITY;
                let op = match (family, ops.len()) {
                    (Family::Contract, 2) => {
                        let desc_b = TensorDescriptor::with_alignment::<T>(&handle, ops[1].0, alignment)?;
                        OperationDescriptor::new_contraction::<T>(
                            &handle,
                            &desc_a,
                            &ops[0].1.modes,
                            ident,
                            &desc_b,
                            &ops[1].1.modes,
                            ident,
                            &desc_d,
                            modes_d,
                            &desc_d,
                            modes_d,
                            compute,
                        )?
                    },
                    (Family::Trinary, 3) => {
                        let desc_b = TensorDescriptor::with_alignment::<T>(&handle, ops[1].0, alignment)?;
                        let desc_c = TensorDescriptor::with_alignment::<T>(&handle, ops[2].0, alignment)?;
                        OperationDescriptor::new_contraction_trinary::<T>(
                            &handle,
                            &desc_a,
                            &ops[0].1.modes,
                            ident,
                            &desc_b,
                            &ops[1].1.modes,
                            ident,
                            &desc_c,
                            &ops[2].1.modes,
                            ident,
                            &desc_d,
                            modes_d,
                            &desc_d,
                            modes_d,
                            compute,
                        )?
                    },
                    (Family::Reduce, 1) => {
                        let add = sys::cutensorOperator_t::CUTENSOR_OP_ADD;
                        OperationDescriptor::new_reduction::<T>(
                            &handle,
                            &desc_a,
                            &ops[0].1.modes,
                            ident,
                            &desc_d,
                            modes_d,
                            &desc_d,
                            modes_d,
                            add,
                            compute,
                        )?
                    },
                    (Family::Permute, 1) => OperationDescriptor::new_permutation::<T>(
                        &handle,
                        &desc_a,
                        &ops[0].1.modes,
                        ident,
                        &desc_d,
                        modes_d,
                        compute,
                    )?,
                    (family, n) => {
                        return Err(rstsr_error!(
                            RuntimeError,
                            "{}: a {family:?} step with {n} operands is not servable",
                            crate::backend::TENSOR_LOWER
                        ));
                    },
                };
                Ok(Arc::new(Plan::new(&handle, op, &pref, limit)?))
            })
        };
        let t_plan = Instant::now();
        let (mut plan, hit) = make_plan(cap as u64)?;
        let required = usize::try_from(plan.required_workspace())?;
        if require_nonzero_workspace && required == 0 {
            if trace {
                let inputs: Vec<&[usize]> = ops.iter().map(|(v, _)| v.shape().as_slice()).collect();
                eprintln!(
                    "{backend} einsum: step {subscripts} [{family:?} {} {} {:?} -> {:?}] ws 0 B, declined (native fallback)",
                    core::any::type_name::<T>(),
                    descriptor_name(compute),
                    inputs,
                    d.shape().as_slice()
                );
            }
            return Ok(false);
        }
        let mut ws: Option<CutensorWorkspace> = None;
        if required > 0 {
            match dev.stream().acquire_cutensor_workspace(required, cap, grow_with_headroom) {
                Ok(buffer) => ws = buffer.map(CutensorWorkspace::from_slot),
                Err(err) if is_oom(&err) => match flags.workspace_oom {
                    WorkspaceOom::Fail => {
                        return Err(workspace_oom_error(required, flags.workspace_policy, flags.workspace_oom, err));
                    },
                    WorkspaceOom::Shrink { floor, steps } => {
                        let mut last = err;
                        let mut shrunk = None;
                        let mut fell_back_native = false;
                        for budget in shrink_ladder(required.min(cap), floor, steps) {
                            let (replan, _) = make_plan(budget as u64)?;
                            let replan_req = usize::try_from(replan.required_workspace())?;
                            if replan_req == 0 {
                                if require_nonzero_workspace {
                                    fell_back_native = true;
                                    break;
                                }
                                shrunk = Some((replan, None));
                                break;
                            }
                            match dev.stream().acquire_cutensor_workspace(replan_req, budget, false) {
                                Ok(buffer) => {
                                    shrunk = Some((replan, buffer.map(CutensorWorkspace::from_slot)));
                                    break;
                                },
                                Err(err) if is_oom(&err) => last = err,
                                Err(err) => return Err(err),
                            }
                        }
                        match shrunk {
                            Some((replan, replan_ws)) => {
                                plan = replan;
                                ws = replan_ws;
                            },
                            None if fell_back_native => return Ok(false),
                            None => {
                                return Err(workspace_oom_error(
                                    required,
                                    flags.workspace_policy,
                                    flags.workspace_oom,
                                    last,
                                ));
                            },
                        }
                    },
                },
                Err(err) => return Err(err),
            }
        }
        let planned_in = if hit { None } else { Some(t_plan.elapsed()) };
        (plan, ws, hit, planned_in)
    };
    let one = <T::Scalar as num::One>::one();
    let zero = <T::Scalar as num::Zero>::zero();
    let d_shape = d.shape().to_vec();
    let d_view = d.view_mut();
    let executed = match family {
        Family::Contract => plan.contract(
            dev,
            ops[0].0.view(),
            ops[1].0.view(),
            None::<TensorView<'_, T, DeviceCuda, IxD>>,
            d_view,
            one,
            zero,
            ws.as_ref(),
        ),
        Family::Trinary => plan.contract_trinary(
            dev,
            ops[0].0.view(),
            ops[1].0.view(),
            ops[2].0.view(),
            None::<TensorView<'_, T, DeviceCuda, IxD>>,
            d_view,
            one,
            zero,
            ws.as_ref(),
        ),
        Family::Reduce => plan.reduce(
            dev,
            ops[0].0.view(),
            None::<TensorView<'_, T, DeviceCuda, IxD>>,
            d_view,
            one,
            zero,
            ws.as_ref(),
        ),
        Family::Permute => plan.permute(dev, ops[0].0.view(), d_view, one, ws.as_ref()),
    };
    if trace {
        let inputs: Vec<&[usize]> = ops.iter().map(|(v, _)| v.shape().as_slice()).collect();
        let planning = if hit { "hit".to_string() } else { format!("planned in {:?}", planned_in.unwrap_or_default()) };
        let outcome = match &executed {
            Ok(()) => format!("ok in {:?}", t0.elapsed()),
            Err(e) => format!("failed after {:?}: {e}", t0.elapsed()),
        };
        eprintln!(
            "{backend} einsum: step {subscripts} [{family:?} {} {} {:?} -> {:?}] {planning}, ws {} B, {outcome}",
            core::any::type_name::<T>(),
            descriptor_name(compute),
            inputs,
            d_shape,
            plan.required_workspace()
        );
    }
    executed?;
    Ok(true)
}
