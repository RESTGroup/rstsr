//! The cuBLASLt driver: `cublasLtMatmul`.
//!
//! The same column-major mapping as the other cuBLAS drivers (it shares [`cublas::prepare`]), but
//! the problem is described by descriptors: a matmul descriptor, four matrix layouts and a
//! heuristic preference, and the kernel is chosen by `cublasLtMatmulAlgoGetHeuristic`.
//!
//! # Resources
//!
//! [`CublasLtHandle`] is the per-ordinal state: one `cublasLtHandle_t`, the lock held across every
//! call on it, and the heuristic cache. A problem is built and asked for its algorithm once per
//! cache key, and the key holds every descriptor field plus the pointer alignment classes (an
//! algorithm states a required alignment per matrix, which `cublasLtMatmul` checks) and the
//! workspace cap in force (an entry planned under a larger cap must not be replayed against a
//! smaller buffer). The workspace is the per-stream slot of
//! [`CudaStreamObj`][crate::stream::CudaStreamObj]: it is the kernels' scratch memory, so two
//! streams of one ordinal never share it.
//!
//! The heuristic is asked in two tiers under [`WorkspacePolicy::Auto`]: the modest 32 MiB first, so
//! a non-emulated product is planned exactly where it is today, and the policy cap only when
//! nothing fits or the chosen algorithm does not satisfy the policy. An emulated rule therefore
//! pays for its workspace only when it actually takes the second query.
//!
//! Every 32F mode is served, `Fast16BF` included (a compute type, where the classic entries only
//! have a handle math mode); of the 64F family `Default` and `Pedantic`, the fixed-point emulation
//! being left to the classic handle and `cublasGemmEx` (Lt accepts the compute type but was
//! measured not to emulate it). The half triples are served with their storage types (half
//! operands, an `f32` or half output) and `f32` scales.

use core::ffi::c_void;
use cudarc::cublas::sys as cb;
use cudarc::cublaslt::sys as lt;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::cublas::{prepare, Served};
use super::cublas_ex::ExScalar;
use super::{scale, verify_readback, AlignedScale, CublasGemmTypes, CublasPlan, Problem, Refusal, RunInfo, Verdict};
use crate::compute_mode::{
    is_oom, shrink_ladder, workspace_oom_error, ComputePolicy, WorkspacePolicy, WorkspaceSizing,
    MODEST_GEMM_WORKSPACE_BYTES,
};
use crate::cublas_wrap::symbols;
use crate::flags::CudaRuntimeFlags;
use crate::kernel::order_output;
use crate::matmul::cublas_args::{self, CublasArgs};
use crate::matmul::geom::GemmGeom;
use crate::prelude_dev::*;

/// Entries kept before the heuristic cache is dropped whole.
const CACHE_MAX: usize = 1024;

/// The same enum in the `cublaslt` bindings: the `cublas` and `cublaslt` modules are generated from
/// one header and differ only in name.
///
/// # Safety
/// `A` and `B` must be the same `#[repr(u32)]` enum.
unsafe fn retyped<A: Copy, B: Copy>(x: A) -> B {
    assert_eq!(core::mem::size_of::<A>(), core::mem::size_of::<B>());
    unsafe { core::mem::transmute_copy(&x) }
}

fn succeeded(status: lt::cublasStatus_t) -> bool {
    status == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

/// One matrix layout as the cache sees it: every field of the descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayoutKey {
    dtype: u32,
    rows: u64,
    cols: u64,
    ld: i64,
    batch: i32,
    stride: i64,
}

/// The stored (column-major) matrix of one cuBLAS slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stored {
    pub rows: u64,
    pub cols: u64,
    pub ld: i64,
}

/// The stored matrices of cuBLAS's slots `A`, `B` and `C`/`D` for these arguments.
///
/// `op(A)` is `m x k`: the stored matrix is `m x k` under `OP_N` and `k x m` under `OP_T`; `op(B)`
/// is `k x n`: stored `k x n` or `n x k`; `C` and `D` are `m x n`.
pub(crate) fn stored_matrices(a: &CublasArgs) -> [Stored; 3] {
    let (m, n, k) = (a.mo as u64, a.no as u64, a.ko as u64);
    let (lda, ldb, ldc) = (a.lda as i64, a.ldb as i64, a.ldc as i64);
    let a_stored = if a.transa { Stored { rows: k, cols: m, ld: lda } } else { Stored { rows: m, cols: k, ld: lda } };
    let b_stored = if a.transb { Stored { rows: n, cols: k, ld: ldb } } else { Stored { rows: k, cols: n, ld: ldb } };
    [a_stored, b_stored, Stored { rows: m, cols: n, ld: ldc }]
}

/// The full problem as the heuristic sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    compute: u32,
    /// Emulation strategy, `None` when no emulation descriptor is attached.
    emulation_strategy: Option<u32>,
    /// Fixed retained mantissa bit count, `None` for the vendor's dynamic control.
    precision: Option<u32>,
    scale: u32,
    trans: [bool; 2],
    /// The layouts of the slots `A`, `B`, `C`, `D` (`D` equals `C`).
    layouts: [LayoutKey; 4],
    /// The effective workspace ceiling in force: the cap of `Auto`, the size of `Fixed`, `0` for
    /// `None`.
    workspace_cap: u64,
    /// Whether the policy queries the modest tier first (`Auto`); `Fixed` and `None` query one
    /// budget keyed by [`Self::workspace_cap`].
    auto_two_tier: bool,
    /// The low address bits of the pointers `A`, `B`, `C`, `D`: an algorithm's alignment
    /// requirement is per matrix, so it is chosen and cached per alignment class.
    align: [u8; 4],
}

/// The low 8 address bits of a pointer: the alignment class the algorithm is checked for.
fn align(ptr: u64) -> u8 {
    (ptr & 0xff) as u8
}

/// The layouts of the three stored matrices, each in its own storage type; batch count and batch
/// stride (in **elements**, like the strided-batched entries) follow
/// [`crate::matmul::cublas_args::batch_strides`], slot to slot.
fn layout_keys(a: &CublasArgs, st: CublasGemmTypes) -> [LayoutKey; 3] {
    let (stride_a, stride_b, stride_c) = crate::matmul::cublas_args::batch_strides(a);
    let dtypes = [st.b, st.a, st.c];
    let mut out = [LayoutKey { dtype: 0, rows: 0, cols: 0, ld: 0, batch: 0, stride: 0 }; 3];
    for (o, ((s, stride), dtype)) in
        out.iter_mut().zip(stored_matrices(a).into_iter().zip([stride_a, stride_b, stride_c]).zip(dtypes))
    {
        *o = LayoutKey { dtype: dtype as u32, rows: s.rows, cols: s.cols, ld: s.ld, batch: a.batch, stride };
    }
    out
}

/// The cache key of one call: its cuBLAS arguments, the three pointers (named after the **geom**
/// operands), the compute type, the emulation controls and the workspace policy.
pub(crate) fn key_with_scale(
    args: &CublasArgs,
    ptrs: [u64; 3],
    st: CublasGemmTypes,
    scale: lt::cudaDataType_t,
    controls: &LtControls,
    policy: WorkspacePolicy,
) -> Key {
    let [a_l, b_l, c_l] = layout_keys(args, st);
    let [ptr_a, ptr_b, ptr_c] = slot_ptrs(ptrs);
    Key {
        compute: controls.compute,
        emulation_strategy: controls.emulation_strategy,
        precision: controls.fixed_bits,
        scale: scale as u32,
        trans: [args.transa, args.transb],
        layouts: [a_l, b_l, c_l, c_l],
        workspace_cap: policy.cap_bytes() as u64,
        auto_two_tier: matches!(policy, WorkspacePolicy::Auto { .. }),
        align: [align(ptr_a), align(ptr_b), align(ptr_c), align(ptr_c)],
    }
}

/// [`key_with_scale`] over the scale type of a Rust scalar.
pub(crate) fn key<T: ExScalar>(
    args: &CublasArgs,
    ptrs: [u64; 3],
    st: CublasGemmTypes,
    controls: &LtControls,
    policy: WorkspacePolicy,
) -> Key {
    // SAFETY: `cudaDataType_t` is the same enum in both modules.
    let scale: lt::cudaDataType_t = unsafe { retyped(T::SCALE) };
    key_with_scale(args, ptrs, st, scale, controls, policy)
}

/// The pointers of cuBLAS's slots `A`, `B`, `C`: `CublasArgs` describes the slots, and slot `A`
/// holds `geom.b` (the operand swap of `cublas_args`), slot `B` `geom.a`.
pub(crate) fn slot_ptrs(ptrs: [u64; 3]) -> [u64; 3] {
    [ptrs[1], ptrs[0], ptrs[2]]
}

/// Everything a cached problem holds: the descriptors and the chosen algorithm. A descriptor
/// that is null was never created (a build that failed half-way).
struct Entry {
    desc: lt::cublasLtMatmulDesc_t,
    layouts: [lt::cublasLtMatrixLayout_t; 4],
    pref: lt::cublasLtMatmulPreference_t,
    algo: lt::cublasLtMatmulAlgo_t,
    /// The workspace this algorithm needs, in bytes (at most the query budget it was asked under).
    workspace: usize,
    /// Which budget tier chose the algorithm.
    sizing: WorkspaceSizing,
    /// The emulation descriptor attached to `desc`, or null when the policy has no emulation.
    emu_desc: *mut c_void,
    /// Whether the chosen algorithm reports the floating-point emulation capability.
    emu_capable: bool,
}

impl Drop for Entry {
    fn drop(&mut self) {
        // Either the ordinal is done with the descriptors, or the cache is cleared under its
        // lock: nothing is running against them.
        unsafe {
            if !self.pref.is_null() {
                lt::cublasLtMatmulPreferenceDestroy(self.pref);
            }
            for l in self.layouts {
                if !l.is_null() {
                    lt::cublasLtMatrixLayoutDestroy(l);
                }
            }
            if !self.desc.is_null() {
                lt::cublasLtMatmulDescDestroy(self.desc);
            }
            if !self.emu_desc.is_null() {
                if let Some(destroy) = symbols::lt_emulation_desc_destroy() {
                    destroy(self.emu_desc);
                }
            }
        }
    }
}

/// Set one matmul-descriptor attribute through the probed entry (`u32` attribute numbers, so a
/// build pinned to an older CUDA still sees the emulation-descriptor attribute).
fn set_desc(desc: lt::cublasLtMatmulDesc_t, attr: u32, value: &impl Sized) -> Option<lt::cublasStatus_t> {
    let set = symbols::lt_matmul_desc_set_attribute()?;
    // SAFETY: `desc` is a live matmul descriptor, `attr` one of its attributes, and `value` is
    // `size_of_val` readable bytes.
    Some(unsafe { set(desc as *mut c_void, attr, value as *const _ as *const c_void, core::mem::size_of_val(value)) })
}

/// Attach the emulation descriptor to the matmul descriptor.
fn attach_emu_desc(desc: lt::cublasLtMatmulDesc_t, emu_desc: *mut c_void) -> Option<lt::cublasStatus_t> {
    set_desc(desc, symbols::CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &emu_desc)
}

/// Set one emulation-descriptor attribute through the probed entry.
fn set_emu_desc(emu_desc: *mut c_void, attr: u32, value: &impl Sized) -> Option<lt::cublasStatus_t> {
    let set = symbols::lt_emulation_desc_set_attribute()?;
    // SAFETY: `emu_desc` is a live emulation descriptor, `attr` one of its attributes, and
    // `value` is `size_of_val` readable bytes.
    Some(unsafe { set(emu_desc, attr, value as *const _ as *const c_void, core::mem::size_of_val(value)) })
}

fn set_layout(
    layout: lt::cublasLtMatrixLayout_t,
    attr: lt::cublasLtMatrixLayoutAttribute_t,
    value: &impl Sized,
) -> lt::cublasStatus_t {
    unsafe {
        lt::cublasLtMatrixLayoutSetAttribute(
            layout,
            attr,
            value as *const _ as *const c_void,
            core::mem::size_of_val(value),
        )
    }
}

fn set_pref(
    pref: lt::cublasLtMatmulPreference_t,
    attr: lt::cublasLtMatmulPreferenceAttributes_t,
    value: &impl Sized,
) -> lt::cublasStatus_t {
    unsafe {
        lt::cublasLtMatmulPreferenceSetAttribute(
            pref,
            attr,
            value as *const _ as *const c_void,
            core::mem::size_of_val(value),
        )
    }
}

/// The status as a refusal; `None` on success.
fn refused(status: lt::cublasStatus_t) -> Option<Refusal> {
    if succeeded(status) {
        None
    } else {
        Some(Refusal::CublasLtStatus(status))
    }
}

/// The emulation controls of one plan, as the cuBLASLt descriptors take them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LtControls {
    /// The compute type, as the ABI-stable header number.
    pub compute: u32,
    /// The strategy of the attached emulation descriptor, or `None` for no emulation.
    pub emulation_strategy: Option<u32>,
    /// The fixed retained mantissa bit count, or `None` for the vendor's dynamic control.
    pub fixed_bits: Option<u32>,
}

/// Resolve the emulation controls of `plan` against the loaded `libcublasLt`.
///
/// An `Emulated` rule needs the emulation descriptor and the algorithm capability bit: without
/// them the rule cannot be honoured and declines. A `Performant` rule falls back to plain
/// arithmetic (non-emulation is acceptable).
pub(super) fn controls(plan: CublasPlan, cc: (i32, i32)) -> Served<LtControls> {
    let Some(mode) = plan.mode() else {
        return Err(Refusal::Cannot(crate::backend::NO_GEMM_PROBLEM));
    };
    let plain = || match plan.compute() {
        Ok(compute) => Ok(LtControls { compute, emulation_strategy: None, fixed_bits: None }),
        Err(why) => Err(Refusal::Cannot(why)),
    };
    #[cfg(rstsr_hip)]
    {
        let _ = cc;
        return match mode.policy {
            ComputePolicy::Effective | ComputePolicy::Pedantic | ComputePolicy::Performant => plain(),
            ComputePolicy::Reduced(_) => {
                Err(Refusal::Cannot("hipBLASLt initial support declines reduced-precision compute policies"))
            },
            ComputePolicy::Emulated => Err(Refusal::Cannot("hipBLASLt has no floating-point emulation controls")),
        };
    }
    #[cfg(not(rstsr_hip))]
    {
        let version = symbols::cublaslt_version();
        let emulation_desc_ready = || -> Served<()> {
            if !symbols::has_lt_emulation_desc() {
                return Err(Refusal::Cannot(crate::backend::NO_EMULATION_DESC));
            }
            if !symbols::has_lt_algo_cap() {
                return Err(Refusal::Cannot(crate::backend::NO_ALGO_CAP));
            }
            Ok(())
        };
        match mode.policy {
            ComputePolicy::Emulated => match plan {
                CublasPlan::F64(_) | CublasPlan::C64(_) => {
                    if !symbols::at_least(version, 130_000) {
                        return Err(Refusal::Cannot(
                            "the loaded libcublasLt has no fixed-point FP64 emulation (13.0 or newer needed)",
                        ));
                    }
                    emulation_desc_ready()?;
                    Ok(LtControls {
                        compute: symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                        emulation_strategy: Some(symbols::STRATEGY_EAGER),
                        fixed_bits: mode.precision.map(|bits| bits.bits()),
                    })
                },
                CublasPlan::F32(_) => {
                    if !symbols::at_least(version, 120_900) {
                        return Err(Refusal::Cannot(
                            "the loaded libcublasLt has no BF16x9 emulation (12.9 or newer needed)",
                        ));
                    }
                    if let Err(why) = crate::compute_mode::cc_serves_bf16x9(cc) {
                        return Err(Refusal::Cannot(why));
                    }
                    emulation_desc_ready()?;
                    Ok(LtControls {
                        compute: symbols::CUBLAS_COMPUTE_32F_EMULATED_16BFX9,
                        emulation_strategy: Some(symbols::STRATEGY_EAGER),
                        fixed_bits: None,
                    })
                },
                _ => Err(Refusal::Cannot("floating-point emulation is not available for this type triple")),
            },
            ComputePolicy::Performant => match plan {
                CublasPlan::F64(_) | CublasPlan::C64(_)
                    if symbols::at_least(version, 130_000) && symbols::has_lt_emulation_desc() =>
                {
                    Ok(LtControls {
                        compute: symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        fixed_bits: None,
                    })
                },
                CublasPlan::F32(_)
                    if symbols::at_least(version, 120_900)
                        && symbols::has_lt_emulation_desc()
                        && crate::compute_mode::cc_serves_bf16x9(cc).is_ok() =>
                {
                    Ok(LtControls {
                        compute: symbols::CUBLAS_COMPUTE_32F_EMULATED_16BFX9,
                        emulation_strategy: Some(symbols::STRATEGY_PERFORMANT),
                        fixed_bits: None,
                    })
                },
                _ => plain(),
            },
            _ => plain(),
        }
    }
}

/// The scale type of a plan, or `None` when the plan has no cuBLASLt problem.
fn scale_type(plan: CublasPlan) -> Option<cb::cudaDataType_t> {
    use cb::cudaDataType_t as D;
    match plan {
        CublasPlan::F32(_) => Some(D::CUDA_R_32F),
        CublasPlan::F64(_) => Some(D::CUDA_R_64F),
        CublasPlan::C32(_) => Some(D::CUDA_C_32F),
        CublasPlan::C64(_) => Some(D::CUDA_C_64F),
        CublasPlan::F16(_) if plan.half_scales() => Some(D::CUDA_R_16F),
        CublasPlan::F16(_) | CublasPlan::F16F32(_) | CublasPlan::BF16(_) | CublasPlan::BF16F32(_) => {
            Some(D::CUDA_R_32F)
        },
        CublasPlan::None => None,
    }
}

/// Ask the heuristic for an algorithm whose workspace fits `max_ws`, checked on exactly these
/// descriptors. `require_emu` narrows the choice to an algorithm that reports the floating-point
/// emulation capability.
///
/// # Safety
/// The handle must be live and its lock held.
fn query_budget(
    handle: lt::cublasLtHandle_t,
    desc: lt::cublasLtMatmulDesc_t,
    layouts: [lt::cublasLtMatrixLayout_t; 4],
    pref: lt::cublasLtMatmulPreference_t,
    max_ws: usize,
    require_emu: bool,
) -> Served<(lt::cublasLtMatmulAlgo_t, usize, bool)> {
    if let Some(r) = refused(set_pref(
        pref,
        lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &(max_ws as u64),
    )) {
        return Err(r);
    }
    let [l_a, l_b, l_c, l_d] = layouts;
    let requested = 8i32;
    let mut results: [lt::cublasLtMatmulHeuristicResult_t; 8] = unsafe { core::mem::zeroed() };
    let mut count = 0i32;
    let status = unsafe {
        lt::cublasLtMatmulAlgoGetHeuristic(
            handle,
            desc,
            l_a,
            l_b,
            l_c,
            l_d,
            pref,
            requested,
            results.as_mut_ptr(),
            &mut count,
        )
    };
    if let Some(r) = refused(status) {
        return Err(r);
    }
    for heuristic in results.iter().take((count.max(0) as usize).min(results.len())) {
        if !succeeded(heuristic.state) {
            continue;
        }
        // the algorithm's configuration for exactly these descriptors (workspace, tiles, ...)
        // [HIP] hipBLASLt has no `AlgoCheck`: the heuristic result is the only validation.
        #[cfg(not(rstsr_hip))]
        let (algo, workspace_size) = {
            let mut checked: lt::cublasLtMatmulHeuristicResult_t = unsafe { core::mem::zeroed() };
            let status =
                unsafe { lt::cublasLtMatmulAlgoCheck(handle, desc, l_a, l_b, l_c, l_d, &heuristic.algo, &mut checked) };
            if !succeeded(status) || !succeeded(checked.state) {
                continue;
            }
            (checked.algo, checked.workspaceSize)
        };
        #[cfg(rstsr_hip)]
        let (algo, workspace_size) = {
            let _ = (handle, desc, l_a, l_b, l_c, l_d);
            (heuristic.algo, heuristic.workspaceSize)
        };
        if workspace_size > max_ws {
            continue;
        }
        let emu_capable = algo_emu_capable(&algo);
        if require_emu && !emu_capable {
            continue;
        }
        return Ok((algo, workspace_size, emu_capable));
    }
    if require_emu {
        // No offered algorithm carries the emulation capability bit within this budget (and at a
        // budget too small for any candidate, none fits at all). Either way this is the rule's
        // definitive answer: the other cuBLAS entries must not answer native arithmetic instead.
        Err(Refusal::NoEmulationAlgo { cap: max_ws })
    } else {
        Err(Refusal::Cannot("no algorithm for this problem (layout, precision or workspace)"))
    }
}

/// Whether an algorithm reports `CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT`.
fn algo_emu_capable(algo: &lt::cublasLtMatmulAlgo_t) -> bool {
    let Some(get) = symbols::lt_algo_cap_get_attribute() else {
        return false;
    };
    let mut capable = 0i32;
    let mut written = 0usize;
    // SAFETY: `algo` is a live algorithm, the attribute is an `i32`, and the output slots are
    // `size_of::<i32>()` and a `usize`.
    let status = unsafe {
        get(
            algo as *const _ as *const c_void,
            symbols::CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT,
            &mut capable as *mut i32 as *mut c_void,
            core::mem::size_of::<i32>(),
            &mut written,
        )
    };
    succeeded(status) && written >= 4 && capable != 0
}

/// Build the descriptors of a `gemm` call and ask the heuristic for its algorithm.
///
/// Every failure is a refusal: nothing has been enqueued at this point.
///
/// # Safety
/// The handle must be live and its lock held.
unsafe fn build(
    handle: lt::cublasLtHandle_t,
    a: &CublasArgs,
    st: CublasGemmTypes,
    scale: lt::cudaDataType_t,
    controls: &LtControls,
    policy: WorkspacePolicy,
    compute_policy: ComputePolicy,
) -> Served<Entry> {
    let require_emu = compute_policy == ComputePolicy::Emulated;
    let Some(create_desc) = symbols::lt_matmul_desc_create() else {
        return Err(Refusal::Cannot(crate::backend::NO_LT_DESC_CREATE));
    };
    let mut desc: lt::cublasLtMatmulDesc_t = core::ptr::null_mut();
    if let Some(r) = refused(unsafe { create_desc(&mut desc as *mut _ as *mut *mut c_void, controls.compute, scale) }) {
        return Err(r);
    }
    // the storage type of the slots `A`, `B`, `C`, `D` (slot A holds `geom.b`, D mirrors C)
    // SAFETY: `cudaDataType_t` is the same enum in both modules.
    let data: [lt::cudaDataType_t; 4] = [st.b, st.a, st.c, st.c].map(|d| unsafe { retyped(d) });
    // From here on a failure drops `entry`, which destroys what was created so far.
    let mut entry = Entry {
        desc,
        layouts: [core::ptr::null_mut(); 4],
        pref: core::ptr::null_mut(),
        algo: unsafe { core::mem::zeroed() },
        workspace: 0,
        sizing: WorkspaceSizing::None,
        emu_desc: core::ptr::null_mut(),
        emu_capable: false,
    };
    let op = |t: bool| if t { cb::cublasOperation_t::CUBLAS_OP_T } else { cb::cublasOperation_t::CUBLAS_OP_N };
    let Some(status) = set_desc(entry.desc, symbols::CUBLASLT_MATMUL_DESC_TRANSA, &op(a.transa)) else {
        return Err(Refusal::Cannot(crate::backend::NO_LT_SET_ATTR));
    };
    if let Some(r) = refused(status) {
        return Err(r);
    }
    let Some(status) = set_desc(entry.desc, symbols::CUBLASLT_MATMUL_DESC_TRANSB, &op(a.transb)) else {
        return Err(Refusal::Cannot(crate::backend::NO_LT_SET_ATTR));
    };
    if let Some(r) = refused(status) {
        return Err(r);
    }
    if let Some(strategy) = controls.emulation_strategy {
        let Some(create_emu) = symbols::lt_emulation_desc_create() else {
            return Err(Refusal::Cannot(crate::backend::NO_EMULATION_DESC));
        };
        let mut emu_desc: *mut c_void = core::ptr::null_mut();
        if let Some(r) = refused(unsafe { create_emu(&mut emu_desc) }) {
            return Err(r);
        }
        entry.emu_desc = emu_desc;
        let strategy = strategy as i32;
        let Some(status) = set_emu_desc(emu_desc, symbols::CUBLASLT_EMULATION_DESC_STRATEGY, &strategy) else {
            return Err(Refusal::Cannot(crate::backend::NO_EMULATION_DESC_ATTRS));
        };
        if let Some(r) = refused(status) {
            return Err(r);
        }
        if controls.compute == symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT {
            let Some(status) = set_fixedpoint(emu_desc, controls.fixed_bits) else {
                return Err(Refusal::Cannot(crate::backend::NO_EMULATION_DESC_ATTRS));
            };
            if let Some(r) = refused(status) {
                return Err(r);
            }
        }
        let Some(status) = attach_emu_desc(entry.desc, emu_desc) else {
            return Err(Refusal::Cannot(crate::backend::NO_LT_SET_ATTR));
        };
        if let Some(r) = refused(status) {
            return Err(r);
        }
    }
    // The batch stride of each slot, in elements (the same triple `cublasGemmStridedBatched`
    // takes).
    let (stride_a, stride_b, stride_c) = cublas_args::batch_strides(a);
    // `D` is `C`: the product is accumulated in place, or written over the unread `C`.
    let [s_a, s_b, s_c] = stored_matrices(a);
    let slots = [s_a, s_b, s_c, s_c].into_iter().zip([stride_a, stride_b, stride_c, stride_c]);
    for (l, ((s, stride), data)) in entry.layouts.iter_mut().zip(slots.zip(data)) {
        if let Some(r) = refused(unsafe { lt::cublasLtMatrixLayoutCreate(l, data, s.rows, s.cols, s.ld) }) {
            return Err(r);
        }
        if a.batch > 1 {
            // a dropped status here would leave a batch-1 layout: only the first slice written
            if let Some(r) = refused(set_layout(
                *l,
                lt::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &a.batch,
            )) {
                return Err(r);
            }
            if let Some(r) = refused(set_layout(
                *l,
                lt::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &stride,
            )) {
                return Err(r);
            }
        }
    }
    let mut pref = core::mem::MaybeUninit::uninit();
    if let Some(r) = refused(unsafe { lt::cublasLtMatmulPreferenceCreate(pref.as_mut_ptr()) }) {
        return Err(r);
    }
    entry.pref = unsafe { pref.assume_init() };
    let layouts = entry.layouts;
    let emulating = controls.emulation_strategy.is_some();
    let (algo, workspace, sizing, emu_capable) = match policy {
        WorkspacePolicy::None => {
            let (algo, workspace, emu_capable) = query_budget(handle, entry.desc, layouts, entry.pref, 0, require_emu)?;
            (algo, workspace, WorkspaceSizing::None, emu_capable)
        },
        WorkspacePolicy::Fixed(bytes) => {
            let (algo, workspace, emu_capable) =
                query_budget(handle, entry.desc, layouts, entry.pref, bytes, require_emu)?;
            let sizing = if workspace == 0 { WorkspaceSizing::None } else { WorkspaceSizing::Fixed };
            (algo, workspace, sizing, emu_capable)
        },
        WorkspacePolicy::Auto { cap } => {
            let tier1 = MODEST_GEMM_WORKSPACE_BYTES.min(cap);
            let first = query_budget(handle, entry.desc, layouts, entry.pref, tier1, require_emu);
            let second = match &first {
                // an emulated rule with an emulation-capable algorithm is already at its best tier
                Ok((_, _, emu_capable)) => {
                    compute_policy == ComputePolicy::Performant && emulating && cap > tier1 && !emu_capable
                },
                Err(_) => cap > tier1,
            };
            if second {
                let (algo, workspace, emu_capable) =
                    query_budget(handle, entry.desc, layouts, entry.pref, cap, require_emu)?;
                let sizing = if workspace == 0 { WorkspaceSizing::None } else { WorkspaceSizing::Cap };
                (algo, workspace, sizing, emu_capable)
            } else {
                let (algo, workspace, emu_capable) = first?;
                let sizing = if workspace == 0 { WorkspaceSizing::None } else { WorkspaceSizing::Modest };
                (algo, workspace, sizing, emu_capable)
            }
        },
    };
    entry.algo = algo;
    entry.workspace = workspace;
    entry.sizing = sizing;
    entry.emu_capable = emu_capable;
    Ok(entry)
}

/// Set the fixed-point mantissa control pair on an emulation descriptor.
fn set_fixedpoint(emu_desc: *mut c_void, fixed_bits: Option<u32>) -> Option<lt::cublasStatus_t> {
    let (control, bits) = match fixed_bits {
        Some(bits) => (symbols::MANTISSA_CONTROL_FIXED as i32, bits as i32),
        None => (symbols::MANTISSA_CONTROL_DYNAMIC as i32, 0i32),
    };
    let status = set_emu_desc(emu_desc, symbols::CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &control)?;
    if !succeeded(status) {
        return Some(status);
    }
    set_emu_desc(emu_desc, symbols::CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT, &bits)
}

/// The per-ordinal cuBLASLt state: the handle, the lock held across every call, and the cache.
pub(crate) struct CublasLtHandle {
    handle: lt::cublasLtHandle_t,
    locked: Mutex<HashMap<Key, Entry>>,
}

// SAFETY: the handle is only used under `locked`.
unsafe impl Send for CublasLtHandle {}
unsafe impl Sync for CublasLtHandle {}

impl CublasLtHandle {
    /// Create the handle on the context of `stream`'s ordinal.
    pub(crate) fn new(stream: &Arc<crate::stream::CudaStreamObj>) -> Result<Self> {
        stream.inner().context().bind_to_thread().map_err(crate::error::map_driver_error)?;
        let mut handle = core::mem::MaybeUninit::<lt::cublasLtHandle_t>::uninit();
        let status = unsafe { lt::cublasLtCreate(handle.as_mut_ptr()) };
        if !succeeded(status) {
            rstsr_raise!(
                RuntimeError,
                "{} matmul: {} status {status:?} while creating the handle",
                crate::backend::BACKEND_LOWER,
                crate::backend::BLASLT
            )?;
        }
        Ok(Self { handle: unsafe { handle.assume_init() }, locked: Mutex::new(HashMap::new()) })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Key, Entry>> {
        self.locked.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for CublasLtHandle {
    fn drop(&mut self) {
        // Entries first: the descriptors must not outlive the handle.
        self.lock().clear();
        unsafe { lt::cublasLtDestroy(self.handle) };
    }
}

/// One attempt of the cuBLASLt driver: the scale type and the storage types follow the plan, and
/// the buffers are re-typed accordingly.
pub(super) fn run<TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Verdict>
where
    TA: 'static,
    TB: 'static,
    TC: Copy + 'static,
    TBuf: 'static,
{
    if plan.gemm_types().is_none() {
        return Ok(Verdict::Declined(Refusal::Cannot(crate::backend::NO_GEMM_PROBLEM)));
    }
    if let Err(why) = plan.compute() {
        return Ok(Verdict::Declined(Refusal::Cannot(why)));
    }
    /// `typed` with the plan's scale type `S` and storage types `A`, `B`, `C`.
    macro_rules! serve {
        ($s:ty, $a:ty, $b:ty, $c:ty) => {
            typed::<$s, $a, $b, $c, TA, TB, TC, TBuf>(p, plan, flags)
        };
    }
    match plan {
        CublasPlan::F32(_) => serve!(f32, f32, f32, f32),
        CublasPlan::F64(_) => serve!(f64, f64, f64, f64),
        CublasPlan::C32(_) => serve!(num::Complex<f32>, num::Complex<f32>, num::Complex<f32>, num::Complex<f32>),
        CublasPlan::C64(_) => serve!(num::Complex<f64>, num::Complex<f64>, num::Complex<f64>, num::Complex<f64>),
        // 16-bit accumulation takes half scales
        CublasPlan::F16(_) if plan.half_scales() => serve!(half::f16, half::f16, half::f16, half::f16),
        CublasPlan::F16(_) => serve!(f32, half::f16, half::f16, half::f16),
        CublasPlan::F16F32(_) => serve!(f32, half::f16, half::f16, f32),
        CublasPlan::BF16(_) => serve!(f32, half::bf16, half::bf16, half::bf16),
        CublasPlan::BF16F32(_) => serve!(f32, half::bf16, half::bf16, f32),
        CublasPlan::None => unreachable!("declined above"),
    }
}

/// Resolve (without launching or allocating) whether cuBLASLt can serve this problem.
pub(super) fn resolve(
    device: &DeviceCuda,
    geom: &GemmGeom,
    plan: CublasPlan,
    ptrs: [u64; 3],
    flags: &CudaRuntimeFlags,
) -> Result<Served<RunInfo>> {
    let Some(st) = plan.gemm_types() else {
        return Ok(Err(Refusal::Cannot(crate::backend::NO_GEMM_PROBLEM)));
    };
    if plan.compute().is_err() {
        return Ok(Err(Refusal::Cannot(crate::backend::NO_GEMM_COMPUTE)));
    }
    let Some(scale) = scale_type(plan) else {
        return Ok(Err(Refusal::Cannot(crate::backend::NO_GEMM_PROBLEM)));
    };
    let cc = device.compute_capability_f()?;
    let controls = match controls(plan, cc) {
        Ok(controls) => controls,
        Err(r) => return Ok(Err(r)),
    };
    let Some(args) = cublas_args::args(geom) else {
        return Ok(Err(Refusal::Cannot(
            "no column-major expression (stepped or reversed layout, no unit-stride operand axis, \
             non-affine batch, or a dimension over i32)",
        )));
    };
    let Some(lt_state) = device.ordinal_obj().cublaslt() else {
        return Ok(Err(Refusal::NoCublasLt));
    };
    // SAFETY: `cudaDataType_t` is the same enum in both modules.
    let scale: lt::cudaDataType_t = unsafe { retyped(scale) };
    let policy = flags.workspace_policy;
    let cache_key = key_with_scale(&args, ptrs, st, scale, &controls, policy);
    let mut cache = lt_state.lock();
    if !cache.contains_key(&cache_key) {
        let compute_policy = plan.mode().expect("the plan carries its compute mode").policy;
        // SAFETY: the handle is live and this thread holds its lock; `build` enqueues nothing.
        let entry = match unsafe { build(lt_state.handle, &args, st, scale, &controls, policy, compute_policy) } {
            Ok(entry) => entry,
            Err(r) => return Ok(Err(r)),
        };
        if cache.len() >= CACHE_MAX {
            cache.clear();
        }
        cache.insert(cache_key, entry);
    }
    let entry = &cache[&cache_key];
    Ok(Ok(RunInfo { workspace_bytes: entry.workspace, workspace_sizing: entry.sizing, verified: None }))
}

fn typed<S: ExScalar, A, B, C, TA, TB, TC, TBuf>(
    p: &Problem<'_, TA, TB, TC, TBuf>,
    plan: CublasPlan,
    flags: &CudaRuntimeFlags,
) -> Result<Verdict>
where
    A: 'static,
    B: 'static,
    C: 'static,
    TA: 'static,
    TB: 'static,
    TC: Copy + 'static,
    TBuf: 'static,
{
    let Some(u) = p.retyped::<A, B, C>() else {
        return Ok(Verdict::Declined(Refusal::Cannot("the buffers are not of the plan's storage types")));
    };
    let (Some(alpha), Some(beta)) = (scale::<S, TC>(p.alpha), scale::<S, TC>(p.beta)) else {
        return Ok(Verdict::Declined(Refusal::Cannot("the output type is not of the plan's family")));
    };
    let (alpha, beta) = (AlignedScale(alpha), AlignedScale(beta));
    let Some(st) = plan.gemm_types() else {
        return Ok(Verdict::Declined(Refusal::Cannot(crate::backend::NO_GEMM_PROBLEM)));
    };
    let Some(scale) = scale_type(plan) else {
        return Ok(Verdict::Declined(Refusal::Cannot(crate::backend::NO_GEMM_PROBLEM)));
    };
    // SAFETY: `cudaDataType_t` is the same enum in both modules.
    let scale: lt::cudaDataType_t = unsafe { retyped(scale) };
    let cc = p.device.compute_capability_f()?;
    let controls = match controls(plan, cc) {
        Ok(controls) => controls,
        Err(r) => return Ok(Verdict::Declined(r)),
    };
    let call = match prepare(&u, p)? {
        Ok(call) => call,
        Err(r) => return Ok(Verdict::Declined(r)),
    };
    let Some(lt_state) = p.device.ordinal_obj().cublaslt() else {
        return Ok(Verdict::Declined(Refusal::NoCublasLt));
    };
    let policy = flags.workspace_policy;
    let mode = plan.mode().expect("the plan carries its compute mode");
    // The readback slot is always locked before the cuBLASLt state (lock order: readback ->
    // lt_state -> workspace -> handle).
    let verify = flags.verify_compute
        && controls.compute == symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT
        && controls.emulation_strategy.is_some();
    let readback = if verify { Some(call.exec.lock_mantissa_readback()?) } else { None };
    let cache_key = key::<S>(&call.args, call.ptrs, st, &controls, policy);
    let mut cache = lt_state.lock();
    if !cache.contains_key(&cache_key) {
        // SAFETY: the handle is live and this thread holds its lock.
        let entry = match unsafe { build(lt_state.handle, &call.args, st, scale, &controls, policy, mode.policy) } {
            Ok(entry) => entry,
            Err(r) => return Ok(Verdict::Declined(r)),
        };
        if cache.len() >= CACHE_MAX {
            cache.clear();
        }
        cache.insert(cache_key, entry);
    }
    let mut launch_key = cache_key;
    let mut workspace_bytes = cache[&cache_key].workspace;
    let mut sizing = cache[&cache_key].sizing;
    let required = workspace_bytes;
    let mut workspace: Option<Arc<CudaBuffer<u8>>> = None;
    if workspace_bytes > 0 {
        match call.exec.acquire_gemm_workspace(workspace_bytes, policy.cap_bytes(), sizing == WorkspaceSizing::Cap) {
            Ok(buffer) => workspace = buffer,
            Err(err) if is_oom(&err) => match flags.workspace_oom {
                WorkspaceOom::Fail => {
                    return Err(workspace_oom_error(required, policy, flags.workspace_oom, err));
                },
                WorkspaceOom::Shrink { floor, steps } => {
                    let mut last = err;
                    let mut shrunk = None;
                    for budget in shrink_ladder(required, floor, steps) {
                        let shrink_policy = WorkspacePolicy::Fixed(budget);
                        let shrink_key = key::<S>(&call.args, call.ptrs, st, &controls, shrink_policy);
                        if !cache.contains_key(&shrink_key) {
                            // SAFETY: the handle is live and this thread holds its lock.
                            let entry = match unsafe {
                                build(lt_state.handle, &call.args, st, scale, &controls, shrink_policy, mode.policy)
                            } {
                                Ok(entry) => entry,
                                // no algorithm at this budget: the next rule should get the call
                                Err(_) => {
                                    return Ok(Verdict::Declined(Refusal::Cannot(
                                        crate::backend::NO_LT_ALGO_AFTER_OOM,
                                    )));
                                },
                            };
                            if cache.len() >= CACHE_MAX {
                                cache.clear();
                            }
                            cache.insert(shrink_key, entry);
                        }
                        let (blocks, shrunk_sizing) = (cache[&shrink_key].workspace, cache[&shrink_key].sizing);
                        if blocks == 0 {
                            shrunk = Some((shrink_key, 0, shrunk_sizing, None));
                            break;
                        }
                        match call.exec.acquire_gemm_workspace(blocks, budget, false) {
                            Ok(buffer) => {
                                shrunk = Some((shrink_key, blocks, shrunk_sizing, buffer));
                                break;
                            },
                            Err(err) if is_oom(&err) => last = err,
                            Err(err) => return Err(err),
                        }
                    }
                    match shrunk {
                        Some((key, bytes, shrunk_sizing, buffer)) => {
                            launch_key = key;
                            workspace_bytes = bytes;
                            sizing = shrunk_sizing;
                            workspace = buffer;
                        },
                        None => {
                            return Err(workspace_oom_error(required, policy, flags.workspace_oom, last));
                        },
                    }
                },
            },
            Err(err) => return Err(err),
        }
    }
    debug_assert!(
        mode.policy != ComputePolicy::Emulated || cache[&launch_key].emu_capable,
        "an emulated rule launches an emulation-capable algorithm"
    );
    let entry = cache.get_mut(&launch_key).expect("the entry was just inserted");
    let (ws_ptr, ws_guard) = match workspace.as_ref() {
        Some(buffer) => {
            debug_assert!(buffer.len() >= workspace_bytes);
            let (ptr, guard) = buffer.read_ptr_on(call.exec);
            (ptr as *mut c_void, Some(guard))
        },
        None => (core::ptr::null_mut(), None),
    };
    let [ptr_a, ptr_b, ptr_c] = slot_ptrs(call.ptrs);
    let ptr = |p: u64| p as *mut c_void;
    // Wire the mantissa readback into the cached emulation descriptor for this one launch, then
    // clear it: a cached entry must never retain a pointer.
    let wired = match readback.as_ref() {
        Some(guard) => {
            let pointer = guard.device_ptr_on();
            let Some(status) = set_emu_desc(
                entry.emu_desc,
                symbols::CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER,
                &pointer,
            ) else {
                return Ok(Verdict::Declined(Refusal::Cannot(crate::backend::NO_EMULATION_DESC_ATTRS)));
            };
            if let Some(r) = refused(status) {
                return Ok(Verdict::Declined(r));
            }
            let Some(status) = attach_emu_desc(entry.desc, entry.emu_desc) else {
                return Ok(Verdict::Declined(Refusal::Cannot(crate::backend::NO_LT_SET_ATTR)));
            };
            if let Some(r) = refused(status) {
                return Ok(Verdict::Declined(r));
            }
            true
        },
        None => false,
    };
    let status = unsafe {
        lt::cublasLtMatmul(
            lt_state.handle,
            entry.desc,
            &alpha.0 as *const S as *const c_void,
            ptr(ptr_a) as *const c_void,
            entry.layouts[0],
            ptr(ptr_b) as *const c_void,
            entry.layouts[1],
            &beta.0 as *const S as *const c_void,
            ptr(ptr_c) as *const c_void,
            entry.layouts[2],
            ptr(ptr_c),
            entry.layouts[3],
            &entry.algo,
            ws_ptr,
            workspace_bytes,
            // the stream handle: the same opaque type in the driver and cublaslt modules
            call.exec.inner().cu_stream().cast::<c_void>() as lt::cudaStream_t,
        )
    };
    if wired {
        let pointer: *mut core::ffi::c_int = core::ptr::null_mut();
        let cleared = set_emu_desc(
            entry.emu_desc,
            symbols::CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER,
            &pointer,
        )
        .is_some_and(succeeded);
        let attached = attach_emu_desc(entry.desc, entry.emu_desc).is_some_and(succeeded);
        if !cleared || !attached {
            rstsr_raise!(
                RuntimeError,
                "{} matmul: the {} emulation descriptor could not be cleared after the product was enqueued",
                crate::backend::BACKEND_LOWER,
                crate::backend::BLASLT
            )?;
        }
    }
    // the workspace was read by the enqueue: its release (if any) is ordered after it
    drop(ws_guard);
    drop(cache);
    match refused(status) {
        None => {
            // the product is enqueued: order the output's allocation stream behind it, so a
            // later read of `c` sees the product
            order_output(u.c, call.exec)?;
            let verified = match &readback {
                Some(guard) => verify_readback(mode, guard.sync_and_read()?)?,
                None => None,
            };
            Ok(Verdict::Ran(RunInfo { workspace_bytes, workspace_sizing: sizing, verified }))
        },
        Some(r) => Ok(Verdict::Declined(r)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_mode::{ComputeMode, Reduction, WorkspacePolicy, WorkspaceSizing};
    use crate::matmul::cublas_args::{args, batch_strides};
    use crate::matmul::geom::resolve_geom;

    fn layout(shape: &[usize], stride: &[isize]) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), stride.to_vec(), 0).unwrap()
    }

    /// (batch, a's strides, b's strides): the four operand orientations, then a strided batch
    /// and a broadcast one.
    fn cases() -> Vec<(&'static str, usize, &'static [isize], &'static [isize])> {
        vec![
            ("a k-contig, b n-contig", 1, &[4, 1], &[5, 1]),
            ("a m-contig, b n-contig", 1, &[1, 4], &[5, 1]),
            ("a k-contig, b k-contig", 1, &[4, 1], &[1, 5]),
            ("a m-contig, b k-contig", 1, &[1, 4], &[1, 5]),
            ("batched", 6, &[4, 1], &[5, 1]),
            ("a broadcast over the batch", 6, &[0, 4, 1], &[5, 1]),
        ]
    }

    fn all(st: cb::cudaDataType_t) -> CublasGemmTypes {
        CublasGemmTypes { a: st, b: st, c: st }
    }

    /// The compute type of a plan, as the cache key takes it.
    fn compute_of(plan: CublasPlan) -> u32 {
        plan.compute().unwrap()
    }

    /// Plain (non-emulating) controls with the given compute type.
    fn plain(compute: u32) -> LtControls {
        LtControls { compute, emulation_strategy: None, fixed_bits: None }
    }

    /// The cache key over the scale type of a Rust scalar.
    fn keyf<T: ExScalar>(
        args: &CublasArgs,
        ptrs: [u64; 3],
        st: CublasGemmTypes,
        compute: u32,
        policy: WorkspacePolicy,
    ) -> Key {
        key::<T>(args, ptrs, st, &plain(compute), policy)
    }

    /// The default workspace policy, as the cache key takes it.
    fn auto() -> WorkspacePolicy {
        WorkspacePolicy::Auto { cap: crate::compute_mode::DEFAULT_GEMM_WORKSPACE_CAP_BYTES }
    }

    fn arguments(a_strides: &[isize], b_strides: &[isize], batch: usize) -> CublasArgs {
        let (m, k, n) = (3usize, 4usize, 5usize);
        let (la, lb, lc) = if batch > 1 {
            // a 2-D stride list gets the batch axis in front, stepping by one matrix
            let batched = |s: &[isize], per: usize| match s.len() {
                2 => vec![per as isize, s[0], s[1]],
                _ => s.to_vec(),
            };
            (
                layout(&[batch, m, k], &batched(a_strides, m * k)),
                layout(&[batch, k, n], &batched(b_strides, k * n)),
                layout(&[batch, m, n], &[(m * n) as isize, n as isize, 1]),
            )
        } else {
            (layout(&[m, k], a_strides), layout(&[k, n], b_strides), layout(&[m, n], &[n as isize, 1]))
        };
        let g = resolve_geom(RowMajor, &lc, &la, &lb).unwrap();
        args(&g).unwrap()
    }

    /// The descriptors declare what `cublas_args` declares: `op(A)` is `n x k` of `geom.b` and
    /// `op(B)` is `k x m` of `geom.a`, each stored one way or the other, and the output `n x m`
    /// with `ldc`; the batch count and the element strides follow the strided-batched triple.
    #[test]
    fn stored_matrices_follow_the_declared_dimensions() {
        for (label, batch, sa, sb) in cases() {
            let a = arguments(sa, sb, batch);
            let [s_a, s_b, s_c] = stored_matrices(&a);
            // cuBLAS's m = our n, n = our m, k = our k
            assert_eq!((a.mo, a.no, a.ko), (5, 3, 4), "{label}");
            let (rows_a, cols_a) = if a.transa { (a.ko as u64, a.mo as u64) } else { (a.mo as u64, a.ko as u64) };
            assert_eq!((s_a.rows, s_a.cols, s_a.ld), (rows_a, cols_a, a.lda as i64), "{label}: slot A");
            let (rows_b, cols_b) = if a.transb { (a.no as u64, a.ko as u64) } else { (a.ko as u64, a.no as u64) };
            assert_eq!((s_b.rows, s_b.cols, s_b.ld), (rows_b, cols_b, a.ldb as i64), "{label}: slot B");
            assert_eq!((s_c.rows, s_c.cols, s_c.ld), (5, 3, a.ldc as i64), "{label}: slot C/D");
            // a declared `ld` is never below the declared row count
            assert!(s_a.ld >= s_a.rows as i64 && s_b.ld >= s_b.rows as i64 && s_c.ld >= s_c.rows as i64, "{label}");

            let keys = layout_keys(&a, all(cb::cudaDataType_t::CUDA_R_32F));
            let strides = batch_strides(&a);
            assert_eq!((keys[0].batch, keys[1].batch, keys[2].batch), (a.batch, a.batch, a.batch), "{label}");
            assert_eq!(
                (keys[0].stride, keys[1].stride, keys[2].stride),
                strides,
                "{label}: strides in elements, by slot"
            );
            assert_eq!(keys[0].rows, s_a.rows);
        }
    }

    /// The key is the whole problem: equal for an equal problem, different in the compute type,
    /// in a transpose, in a batch stride, and in the alignment class of any pointer.
    #[test]
    fn key_is_the_whole_problem() {
        let (plain, transposed) = (arguments(&[4, 1], &[5, 1], 1), arguments(&[1, 4], &[1, 5], 1));
        let ptrs = [0x1000, 0x2000, 0x3000];
        let f32_effective = compute_of(CublasPlan::F32(ComputeMode::effective()));
        let f32_tf32 = compute_of(CublasPlan::F32(ComputeMode::reduced(Reduction::Tf32)));
        let base = keyf::<f32>(&plain, ptrs, all(cb::cudaDataType_t::CUDA_R_32F), f32_effective, auto());
        assert_eq!(base, keyf::<f32>(&plain, ptrs, all(cb::cudaDataType_t::CUDA_R_32F), f32_effective, auto()));
        assert_ne!(base, keyf::<f32>(&plain, ptrs, all(cb::cudaDataType_t::CUDA_R_32F), f32_tf32, auto()));
        assert_ne!(base, keyf::<f32>(&transposed, ptrs, all(cb::cudaDataType_t::CUDA_R_32F), f32_effective, auto()));
        assert_ne!(
            base,
            keyf::<f32>(
                &arguments(&[4, 1], &[5, 1], 6),
                ptrs,
                all(cb::cudaDataType_t::CUDA_R_32F),
                f32_effective,
                auto()
            )
        );
        for i in 0..3 {
            let mut p = ptrs;
            p[i] += 4;
            assert_ne!(
                base,
                keyf::<f32>(&plain, p, all(cb::cudaDataType_t::CUDA_R_32F), f32_effective, auto()),
                "pointer {i}"
            );
        }
        // 256-byte-equivalent addresses are one class
        let far = [ptrs[0] + 0x100, ptrs[1], ptrs[2]];
        assert_eq!(base, keyf::<f32>(&plain, far, all(cb::cudaDataType_t::CUDA_R_32F), f32_effective, auto()));
        // the scale type is the output type
        let scale = |k: &Key| k.scale;
        assert_eq!(scale(&base), lt::cudaDataType_t::CUDA_R_32F as u32);
        let f64_effective = compute_of(CublasPlan::F64(ComputeMode::effective()));
        assert_eq!(
            scale(&keyf::<f64>(&plain, ptrs, all(cb::cudaDataType_t::CUDA_R_64F), f64_effective, auto())),
            lt::cudaDataType_t::CUDA_R_64F as u32
        );
    }

    /// The cache key holds the workspace policy: a larger cap and the two-tier flag are distinct
    /// problems, so an entry planned under a larger cap is never replayed.
    #[test]
    fn key_is_keyed_by_the_workspace_policy() {
        let a = arguments(&[4, 1], &[5, 1], 1);
        let ptrs = [0x1000, 0x2000, 0x3000];
        let compute = compute_of(CublasPlan::F32(ComputeMode::effective()));
        let st = all(cb::cudaDataType_t::CUDA_R_32F);
        let auto32 = keyf::<f32>(&a, ptrs, st, compute, WorkspacePolicy::Auto { cap: 32 << 20 });
        let auto64 = keyf::<f32>(&a, ptrs, st, compute, WorkspacePolicy::Auto { cap: 64 << 20 });
        let fixed32 = keyf::<f32>(&a, ptrs, st, compute, WorkspacePolicy::Fixed(32 << 20));
        assert_eq!(auto32.workspace_cap, 32 << 20);
        assert!(auto32.auto_two_tier);
        assert_eq!(auto64.workspace_cap, 64 << 20);
        assert_eq!(fixed32.workspace_cap, 32 << 20);
        assert!(!fixed32.auto_two_tier);
        assert_ne!(auto32, auto64);
        assert_ne!(auto32, fixed32);
        let none = keyf::<f32>(&a, ptrs, st, compute, WorkspacePolicy::None);
        assert_eq!(none.workspace_cap, 0);
        assert!(!none.auto_two_tier);
    }

    /// The classic sizing rule: an emulated policy gets the cap, the others the modest tier, and a
    /// `0` budget provides nothing.
    #[test]
    fn classic_workspace_plan_follows_the_policy() {
        use crate::matmul::drivers::cublas::classic_workspace_plan;
        let modest = crate::compute_mode::MODEST_GEMM_WORKSPACE_BYTES;
        let auto = WorkspacePolicy::Auto { cap: 512 << 20 };
        assert_eq!(classic_workspace_plan(auto, true), (512 << 20, WorkspaceSizing::Cap));
        assert_eq!(
            classic_workspace_plan(WorkspacePolicy::Auto { cap: 64 << 20 }, true),
            (64 << 20, WorkspaceSizing::Cap)
        );
        assert_eq!(classic_workspace_plan(auto, false), (modest, WorkspaceSizing::Modest));
        assert_eq!(
            classic_workspace_plan(WorkspacePolicy::Auto { cap: 8 << 20 }, false),
            (8 << 20, WorkspaceSizing::Modest)
        );
        assert_eq!(classic_workspace_plan(WorkspacePolicy::Auto { cap: 0 }, true), (0, WorkspaceSizing::None));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::Auto { cap: 0 }, false), (0, WorkspaceSizing::None));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::Fixed(16 << 20), false), (16 << 20, WorkspaceSizing::Fixed));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::Fixed(0), true), (0, WorkspaceSizing::None));
        assert_eq!(classic_workspace_plan(WorkspacePolicy::None, true), (0, WorkspaceSizing::None));
    }

    /// The shrink ladder halves below the initial budget down to the floor, and never loops.
    #[test]
    fn shrink_ladder_halves_to_the_floor() {
        use crate::compute_mode::shrink_ladder;
        assert_eq!(shrink_ladder(100, 1, 10), vec![50, 25, 12, 6, 3, 1]);
        assert_eq!(shrink_ladder(100, 10, 10), vec![50, 25, 12]);
        assert_eq!(shrink_ladder(100, 1, 2), vec![50, 25]);
        assert_eq!(shrink_ladder(100, 1, 0), Vec::<usize>::new());
        assert_eq!(shrink_ladder(100, 100, 10), Vec::<usize>::new());
        assert_eq!(shrink_ladder(100, 200, 10), Vec::<usize>::new());
        assert_eq!(shrink_ladder(0, 0, 10), Vec::<usize>::new());
        let ladder = shrink_ladder(1 << 20, 4096, 32);
        assert!(!ladder.is_empty());
        for pair in ladder.windows(2) {
            assert!(pair[1] < pair[0], "{pair:?}");
        }
        assert!(ladder.iter().all(|&b| (4096..1 << 20).contains(&b)));
    }

    /// The `cublas` and `cublaslt` bindings spell the data-type enum twice: every value the
    /// drivers pass keeps its name and value.
    #[test]
    fn retyped_data_types_keep_their_values() {
        let data: lt::cudaDataType_t = unsafe { retyped(cb::cudaDataType_t::CUDA_R_32F) };
        assert_eq!(data, lt::cudaDataType_t::CUDA_R_32F);
        for d in [
            cb::cudaDataType_t::CUDA_R_16F,
            cb::cudaDataType_t::CUDA_R_16BF,
            cb::cudaDataType_t::CUDA_C_32F,
            cb::cudaDataType_t::CUDA_C_64F,
        ] {
            let same: lt::cudaDataType_t = unsafe { retyped(d) };
            assert_eq!(d as u32, same as u32, "{d:?}");
        }
    }

    /// A plan with mixed storage keys its slots apart: half operands with an `f32` output is
    /// another problem than all-`f32`, and another than all-half.
    #[test]
    fn key_tells_the_storage_types_apart() {
        use cb::cudaDataType_t as D;
        let a = arguments(&[4, 1], &[5, 1], 1);
        let ptrs = [0x1000, 0x2000, 0x3000];
        let compute = compute_of(CublasPlan::F32(ComputeMode::effective()));
        let f32 = keyf::<f32>(&a, ptrs, all(D::CUDA_R_32F), compute, auto());
        let h_f32 = keyf::<f32>(
            &a,
            ptrs,
            CublasGemmTypes { a: D::CUDA_R_16F, b: D::CUDA_R_16F, c: D::CUDA_R_32F },
            compute,
            auto(),
        );
        let h16 = keyf::<f32>(&a, ptrs, all(D::CUDA_R_16F), compute, auto());
        assert_ne!(f32, h_f32);
        assert_ne!(f32, h16);
        let dtypes = |k: &Key| k.layouts.map(|l| l.dtype);
        // slot A holds `geom.b`, slot B `geom.a`: both of the operands' type
        assert_eq!(dtypes(&h_f32), [D::CUDA_R_16F, D::CUDA_R_16F, D::CUDA_R_32F, D::CUDA_R_32F].map(|d| d as u32));
    }

    /// The pointers follow the slots: `geom.b` in cuBLAS's `A`, `geom.a` in its `B`.
    #[test]
    fn pointers_follow_the_slots() {
        assert_eq!(slot_ptrs([0x10, 0x20, 0x30]), [0x20, 0x10, 0x30]);
    }

    /// cuBLASLt resolves its own emulation controls: the emulated compute type and the eager
    /// strategy for `Emulated`, the performant strategy for `Performant`, plain otherwise.
    #[test]
    fn emulation_controls_follow_the_policy() {
        #[cfg(rstsr_hip)]
        {
            for plan in [
                CublasPlan::F32(ComputeMode::emulated()),
                CublasPlan::F64(ComputeMode::emulated()),
                CublasPlan::C32(ComputeMode::emulated()),
                CublasPlan::F16(ComputeMode::emulated()),
            ] {
                let err = controls(plan, (12, 0)).expect_err("hipBLASLt has no emulation controls");
                assert!(err.to_string().contains("emulation controls"), "{err}");
            }
            let effective = controls(CublasPlan::F64(ComputeMode::effective()), (12, 0)).unwrap();
            assert_eq!(effective.compute, symbols::CUBLAS_COMPUTE_64F);
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            // the controls depend on the loaded library: without the emulation descriptor, or below
            // the needed version, `Emulated` declines; with both, the eager strategy is requested
            let version = symbols::cublaslt_version();
            let lt_ready = symbols::has_lt_emulation_desc() && symbols::has_lt_algo_cap();
            let f64_ready = lt_ready && symbols::at_least(version, 130_000);
            let f32_ready = lt_ready && symbols::at_least(version, 120_900);
            match controls(CublasPlan::F64(ComputeMode::emulated()), (12, 0)) {
                Ok(c) => {
                    assert_eq!(c.compute, symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT);
                    assert_eq!(c.emulation_strategy, Some(symbols::STRATEGY_EAGER));
                },
                Err(Refusal::Cannot(why)) => {
                    assert!(!f64_ready);
                    // a library below the version gate is told which version it needs
                    if !symbols::at_least(version, 130_000) {
                        assert!(why.contains("13.0"), "{why}");
                    }
                },
                Err(r) => panic!("unexpected refusal: {r}"),
            }
            match controls(CublasPlan::F64(ComputeMode::emulated_fixed(55)), (12, 0)) {
                Ok(c) => assert_eq!(c.fixed_bits, Some(55)),
                Err(Refusal::Cannot(_)) => assert!(!f64_ready),
                Err(r) => panic!("unexpected refusal: {r}"),
            }
            // `f32` emulation is BF16x9 with no mantissa control
            match controls(CublasPlan::F32(ComputeMode::emulated()), (10, 0)) {
                Ok(c) => {
                    assert_eq!(c.compute, symbols::CUBLAS_COMPUTE_32F_EMULATED_16BFX9);
                    assert_eq!(c.fixed_bits, None);
                },
                Err(Refusal::Cannot(_)) => assert!(!f32_ready),
                Err(r) => panic!("unexpected refusal: {r}"),
            }
            // `Emulated` on an output type without emulation declines
            for plan in [CublasPlan::C32(ComputeMode::emulated()), CublasPlan::F16(ComputeMode::emulated())] {
                assert!(matches!(controls(plan, (10, 0)), Err(Refusal::Cannot(_))));
            }
        }
    }

    /// The cache key tells an emulated problem from a plain one and a fixed from a dynamic
    /// mantissa count, so an entry is never replayed with another arithmetic.
    #[test]
    fn key_tells_the_emulation_controls_apart() {
        let a = arguments(&[4, 1], &[5, 1], 1);
        let ptrs = [0x1000, 0x2000, 0x3000];
        let st = all(cb::cudaDataType_t::CUDA_R_64F);
        let scale: lt::cudaDataType_t = unsafe { retyped(cb::cudaDataType_t::CUDA_R_64F) };
        let plain_controls = plain(symbols::CUBLAS_COMPUTE_64F);
        let eager = LtControls {
            compute: symbols::CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
            emulation_strategy: Some(symbols::STRATEGY_EAGER),
            fixed_bits: None,
        };
        let fixed = LtControls { fixed_bits: Some(55), ..eager };
        let performant = LtControls { emulation_strategy: Some(symbols::STRATEGY_PERFORMANT), ..eager };
        let base = key_with_scale(&a, ptrs, st, scale, &plain_controls, auto());
        let eager_key = key_with_scale(&a, ptrs, st, scale, &eager, auto());
        assert_ne!(base, eager_key, "the compute type is part of the key");
        assert_ne!(eager_key, key_with_scale(&a, ptrs, st, scale, &fixed, auto()), "the precision");
        #[cfg(rstsr_hip)]
        let _ = &performant;
        #[cfg(not(rstsr_hip))]
        assert_ne!(eager_key, key_with_scale(&a, ptrs, st, scale, &performant, auto()), "the strategy");
    }

    /// The batch attributes of a built entry read back as declared, on every slot: this is what
    /// the status-checked `set_layout` calls write (a dropped status there used to leave a
    /// batch-1 layout — only the first slice written, the rest of the output untouched).
    #[test]
    fn batch_attributes_read_back() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
        let mut handle = core::mem::MaybeUninit::uninit();
        assert_eq!(unsafe { lt::cublasLtCreate(handle.as_mut_ptr()) }, lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
        let handle = unsafe { handle.assume_init() };
        let a = arguments(&[4, 1], &[5, 1], 3);
        use cb::cudaDataType_t as D;
        // DTK hipBLASLt rejects this fp64 batched probe; use its f32 path for the same
        // layout attributes. The f64 runtime chain falls back to hipBLAS.
        #[cfg(rstsr_hip)]
        let hip_dtk = crate::hiprc::ABI_FAMILY == "dtk";
        #[cfg(not(rstsr_hip))]
        let hip_dtk = false;
        let data = if hip_dtk { D::CUDA_R_32F } else { D::CUDA_R_64F };
        let compute = if hip_dtk { symbols::CUBLAS_COMPUTE_32F } else { symbols::CUBLAS_COMPUTE_64F };
        let st = CublasGemmTypes { a: data, b: data, c: data };
        // SAFETY: a fresh handle used by this test alone; `build` enqueues nothing.
        let controls = plain(compute);
        let scale: lt::cudaDataType_t = unsafe { retyped(data) };
        let entry =
            unsafe { build(handle, &a, st, scale, &controls, auto(), ComputeMode::effective().policy) }.unwrap();
        // the strides cuBLASLt must see, by its slots: A holds `geom.b`, B `geom.a`, D mirrors C
        let (stride_a, stride_b, stride_c) = batch_strides(&a);
        fn read<T: Sized>(
            l: lt::cublasLtMatrixLayout_t,
            attr: lt::cublasLtMatrixLayoutAttribute_t,
            buf: &mut T,
        ) -> usize {
            let mut written = 0usize;
            assert_eq!(
                unsafe {
                    lt::cublasLtMatrixLayoutGetAttribute(
                        l,
                        attr,
                        buf as *mut T as *mut c_void,
                        core::mem::size_of::<T>(),
                        &mut written,
                    )
                },
                lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            written
        }
        for (l, stride) in entry.layouts.iter().zip([stride_a, stride_b, stride_c, stride_c]) {
            let mut count = 0i32;
            let written = read(*l, lt::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &mut count);
            assert_eq!((written, count), (4, a.batch), "batch count");
            let mut offset = 0i64;
            let written =
                read(*l, lt::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &mut offset);
            assert_eq!((written, offset), (8, stride), "batch stride");
        }
        drop(entry);
        unsafe { lt::cublasLtDestroy(handle) };
    }
}
