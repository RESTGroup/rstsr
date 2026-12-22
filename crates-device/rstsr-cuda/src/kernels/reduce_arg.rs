//! argmin/argmax: the reduction that cannot be split into independent slots.
//!
//! # The shape of the problem
//!
//! [`super::reduce_pair`] reduces two independent quantities in one tree: `Σx` and `Σx²` never
//! consult each other, and only the writer combines them. An arg-reduction is the opposite — the
//! accumulator is a *pair that moves together*. When a new element wins, its index must come with
//! it, so the combine reads both slots and writes both. That is why this is a separate kernel and
//! not a third row in the pair table.
//!
//! Concretely the accumulator is `(value, index)`; it is packed into a struct and shuffled as two
//! registers, because `__shfl_down_sync` has no struct overload.
//!
//! # The tie-break is pinned by the CPU, not invented here
//!
//! The CPU keeps the **smaller logical index**
//! (`rstsr-native-impl/src/cpu_serial/reduction.rs`, `reduce_all_unraveled_arg_fold_cpu_serial`,
//! "cond 2: current value is same with previous value, return smaller index"), where "logical"
//! means the C-order raveled index over the reduced axes — independent of memory layout. Sequential
//! left-to-right traversal over C-order can never see a smaller index after a larger one, so on the
//! CPU the rule reduces to *first occurrence wins*.
//!
//! Here it is written out as a lexicographic comparison instead, because a tree visits its blocks
//! in an order the fold does not see: `(v, i)` replaces `(v', i')` iff the value is strictly
//! better, or equal and `i < i'`. Under the flat-index enumeration the two rules agree, and the
//! comparison form stays correct if the tree ever changes shape.
//!
//! # NaN, exactly as the CPU does it
//!
//! The CPU's four policies are asymmetric on purpose, and the kernel copies them rather than
//! "doing the sane thing":
//!
//! - **plain `argmin`/`argmax`**: the comparison is `y > x` and the tie test `y == x`. Both are
//!   false when either operand is NaN, so a NaN that arrives first **wins forever** (`argmax([NaN,
//!   5]) == 0`), and a NaN that arrives later is ignored. No special case is written here: the two
//!   false answers fall out of the lexicographic test.
//! - **`nanargmin`/`nanargmax`**: a NaN element is skipped entirely *before* it can seed the
//!   accumulator (`f_comp_nan_max` returns `None`, meaning "leave the accumulator alone"). So an
//!   all-NaN contraction has **no** answer, which is why the accumulator needs an explicit empty
//!   state rather than an identity value.
//!
//! # The empty state, and why the identity trick does not work here
//!
//! The unary kernel's tail lanes keep the operation's identity and take part in the tree, which is
//! free because `0` cannot change a sum. There is no index that cannot change an argmax: index `0`
//! is a real position. So the accumulator carries `RSTSR_ARG_NONE` — an index that is out of range
//! by construction — and the combine treats it as "no element yet". Both the per-lane fold and the
//! tree use the *same* combine, so the rule is written once.
//!
//! A contraction that stays empty to the very end (only possible for the NaN policies) is written
//! as `n_contract`, an out-of-range index, and the caller turns that into an error — see
//! [`crate::arg_ops`].
//!
//! # Enumeration order is the logical index
//!
//! The kernel writes `t.i = m`, so `m` must be the caller-order C-order raveled index. The planner
//! guarantees this by taking [`super::reduce_plan::ContractOrder::Logical`]: the longest
//! arithmetic-progression suffix of the caller-order contracted axes becomes `m = inner` with
//! `offset = inner * step + outer_map(outer)`, so `m` counts in caller order even when the
//! contracted block is gapped, permuted, or has a size-1 axis in the middle.
//!
//! # Unraveled coordinates
//!
//! The unraveled rows reuse the raveled index buffer: one reduced axis returns it directly, and
//! several axes run [`reduce_arg_coords_launch`], one thread per output, to decompose each index in
//! caller-order C-order and scatter the coordinates into one buffer per axis. The decomposition is
//! dtype-free and reads the same caller-order block the raveled kernel enumerated, so it adds no
//! new acceptance and no output-sized host read-back.

use super::reduce_plan::{keep_map_struct, map_width, ReducePlanK};
use super::reduce_unary::{
    combine_geometry, reduce_unary_function, render as render_for, vload_helpers, VecMode,
    MAX_WARPS_PER_BLOCK as MAX_WARPS,
};
use crate::backend::BACKEND_LOWER as backend;
use crate::dtype::CudaDType;
use crate::kernels_ops::{FlatLayout, KernelScratch, LayoutPack};
use crate::prelude_dev::*;

/// One of the four arg policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArgOp {
    Max,
    Min,
    NanMax,
    NanMin,
}

impl ArgOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Max => "argmax",
            Self::Min => "argmin",
            Self::NanMax => "nanargmax",
            Self::NanMin => "nanargmin",
        }
    }

    /// The strict comparison, mirrored per policy: `max`/`nanmax` accept a *larger* value.
    fn cmp(self) -> &'static str {
        match self {
            Self::Max | Self::NanMax => ">",
            Self::Min | Self::NanMin => "<",
        }
    }

    /// `true` for the policies that drop NaN elements before they can seed the accumulator.
    pub(crate) fn skips_nan(self) -> bool {
        matches!(self, Self::NanMax | Self::NanMin)
    }

    /// The NaN guard, or a branch that never runs.
    ///
    /// A plain policy must **not** skip NaN — a leading NaN has to win — so the guard is emitted as
    /// `if (0)`, which the compiler removes. Writing the guard unconditionally and passing a flag
    /// would work too, but then the plain rows would carry a comparison against a NaN with
    /// different semantics (`b.v != b.v` is *true* for NaN, so it would have to be inverted), and
    /// the two policies would differ by a negation rather than by a branch.
    fn nan_guard(self) -> &'static str {
        match self {
            Self::NanMax | Self::NanMin => "if (b.v != b.v) { return a; }",
            Self::Max | Self::Min => "if (0) { return a; }",
        }
    }
}

/// `rstsr_argacc`, its empty state and its combine. The per-lane fold, the tree and both combine
/// kernels all call `rstsr_arg_comb`, so "better" cannot mean two things in two places.
const ARG_ACC_PREAMBLE: &str = r#"
struct rstsr_argacc {
    @TIN@ v;
    rstsr_usz i;
};

#define RSTSR_ARG_NONE ((rstsr_usz)(~(rstsr_usz)0))

__device__ __forceinline__ rstsr_argacc rstsr_arg_comb(rstsr_argacc a, rstsr_argacc b) {
    @NAN_GUARD@
    if (a.i == RSTSR_ARG_NONE) { return b; }
    if (b.i == RSTSR_ARG_NONE) { return a; }
    if ((b.v @CMP@ a.v) || (b.v == a.v && b.i < a.i)) { return b; }
    return a;
}
"#;

/// The kernel. `@NAME@` per policy so a profiler shows which one is running.
///
/// The accumulator is a struct of `(value, index)`. The index is `rstsr_usz` — wide enough for any
/// contraction — and travels through the tree beside the value in every stage, which is the whole
/// difference from the pair kernel.
const REDUCE_ARG_ENTRY: &str = r#"
@KEEP_MAP@
@ARG_ACC@

#define RSTSR_STORE(V) do { \
    if (j < n_out) { \
        if (split == 1) c[j] = (@TOUT@)((V).i == RSTSR_ARG_NONE ? n_contract : (V).i); \
        else { pval[cta * n_out + j] = (V).v; pidx[cta * n_out + j] = (V).i; } \
    } \
} while (0)

#define RSTSR_ARG_FOLD(ACC, OFF, IDX) do { \
    rstsr_argacc _t; \
    _t.v = ap[(OFF)]; \
    _t.i = (IDX); \
    (ACC) = rstsr_arg_comb((ACC), _t); \
} while (0)

extern "C" __launch_bounds__(@BLOCK@) __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TIN@* __restrict__ pval,
    rstsr_usz* __restrict__ pidx,
    const @TIN@* __restrict__ a,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz con_run,
    rstsr_isz step,
    rstsr_keep_map con_outer,
    rstsr_keep_map keep,
    rstsr_usz split,
    rstsr_usz chunk)
{
    const rstsr_usz lane = (rstsr_usz)threadIdx.x & (@LANES@ - 1u);
    const rstsr_usz j = (rstsr_usz)blockIdx.x * @OPB@ + ((rstsr_usz)threadIdx.x >> @LOG2_LANES@);
    const rstsr_usz cta = (rstsr_usz)blockIdx.y;

    const rstsr_isz base = rstsr_keep_base(j, keep, @LANES@);

    const rstsr_usz start = cta * chunk;
    const rstsr_usz end = (start + chunk < n_contract) ? (start + chunk) : n_contract;

    // Out-of-range threads keep an empty accumulator and still reach the shuffles: the combine has
    // no identity, so "empty" has to be an explicit state rather than a value.
#if @UNROLL@ == 4
    rstsr_argacc acc0, acc1, acc2, acc3;
    acc0.v = (@TIN@)0; acc1.v = (@TIN@)0; acc2.v = (@TIN@)0; acc3.v = (@TIN@)0;
    acc0.i = RSTSR_ARG_NONE; acc1.i = RSTSR_ARG_NONE; acc2.i = RSTSR_ARG_NONE; acc3.i = RSTSR_ARG_NONE;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        if (con_run == n_contract) {
            // Four independent chains hide load latency on the read-heavy fast path.
            const rstsr_usz stride = @LANES@;
            rstsr_usz m = start + lane;
            for (; m + 3u * stride < end; m += 4u * stride) {
                RSTSR_ARG_FOLD(acc0, (rstsr_isz)m * step, m);
                RSTSR_ARG_FOLD(acc1, (rstsr_isz)(m + stride) * step, m + stride);
                RSTSR_ARG_FOLD(acc2, (rstsr_isz)(m + 2u * stride) * step, m + 2u * stride);
                RSTSR_ARG_FOLD(acc3, (rstsr_isz)(m + 3u * stride) * step, m + 3u * stride);
            }
            if (m < end) { RSTSR_ARG_FOLD(acc0, (rstsr_isz)m * step, m); m += stride; }
            if (m < end) { RSTSR_ARG_FOLD(acc1, (rstsr_isz)m * step, m); m += stride; }
            if (m < end) { RSTSR_ARG_FOLD(acc2, (rstsr_isz)m * step, m); }
        } else if (con_run >= @LANES@) {
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oo = rstsr_keep_offset(outer, con_outer);
                for (;;) {
                    if (m + 3u * @LANES@ < end && inner + 3u * @LANES@ < con_run) {
                        RSTSR_ARG_FOLD(acc0, (rstsr_isz)inner * step + oo, m);
                        RSTSR_ARG_FOLD(acc1, (rstsr_isz)(inner + @LANES@) * step + oo, m + @LANES@);
                        RSTSR_ARG_FOLD(acc2, (rstsr_isz)(inner + 2u * @LANES@) * step + oo, m + 2u * @LANES@);
                        RSTSR_ARG_FOLD(acc3, (rstsr_isz)(inner + 3u * @LANES@) * step + oo, m + 3u * @LANES@);
                        m += 4u * @LANES@;
                        inner += 4u * @LANES@;
                        while (inner >= con_run) {
                            inner -= con_run;
                            ++outer;
                            oo = rstsr_keep_offset(outer, con_outer);
                        }
                        if (m >= end) break;
                        continue;
                    }
                    RSTSR_ARG_FOLD(acc0, (rstsr_isz)inner * step + oo, m);
                    m += @LANES@;
                    if (m >= end) break;
                    inner += @LANES@;
                    while (inner >= con_run) {
                        inner -= con_run;
                        ++outer;
                        oo = rstsr_keep_offset(outer, con_outer);
                    }
                }
            }
        } else {
            for (rstsr_usz m = start + lane; m < end; m += @LANES@) {
                const rstsr_usz outer = m / con_run;
                const rstsr_usz inner = m - outer * con_run;
                RSTSR_ARG_FOLD(acc0, (rstsr_isz)inner * step + rstsr_keep_offset(outer, con_outer), m);
            }
        }
    }
    rstsr_argacc acc = rstsr_arg_comb(rstsr_arg_comb(acc0, acc1), rstsr_arg_comb(acc2, acc3));
#else
    rstsr_argacc acc;
    acc.v = (@TIN@)0;
    acc.i = RSTSR_ARG_NONE;

    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        if (con_run == n_contract) {
            for (rstsr_usz m = start + lane; m < end; m += @LANES@) {
                rstsr_argacc t;
                t.v = ap[(rstsr_isz)m * step];
                t.i = m;                   // the logical index: enumeration order is C-order
                acc = rstsr_arg_comb(acc, t);
            }
        } else if (con_run >= @LANES@) {
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oo = rstsr_keep_offset(outer, con_outer);
                for (;;) {
                    rstsr_argacc t;
                    t.v = ap[(rstsr_isz)inner * step + oo];
                    t.i = m; // con_run + con_outer preserve caller-order C-order index
                    acc = rstsr_arg_comb(acc, t);
                    m += @LANES@;
                    if (m >= end) break;
                    inner += @LANES@;
                    while (inner >= con_run) {
                        inner -= con_run;
                        ++outer;
                        oo = rstsr_keep_offset(outer, con_outer);
                    }
                }
            }
        } else {
            for (rstsr_usz m = start + lane; m < end; m += @LANES@) {
                const rstsr_usz outer = m / con_run;
                const rstsr_usz inner = m - outer * con_run;
                const rstsr_isz off = (rstsr_isz)inner * step + rstsr_keep_offset(outer, con_outer);
                rstsr_argacc t;
                t.v = ap[off];
                t.i = m;                   // con_run + con_outer preserve caller-order C-order index
                acc = rstsr_arg_comb(acc, t);
            }
        }
    }
#endif

    __syncwarp();
    const int ws = warpSize;
    for (int off = (@LANES@ <= 32 ? (@LANES@ >> 1) : (ws >> 1)); off > 0; off >>= 1) {
        rstsr_argacc other;
        other.v = __shfl_down_sync(__activemask(), acc.v, off);
        other.i = __shfl_down_sync(__activemask(), acc.i, off);
        acc = ((((rstsr_usz)off + lane) < @LANES@) ? rstsr_arg_comb(acc, other) : acc);
    }

    const int nw = @LANES@ / ws;
    if (@LANES@ > 32 && nw > 1) {
        __shared__ rstsr_argacc wpart[@MAXW@];
        const int tl = (int)((unsigned)threadIdx.x & (unsigned)(ws - 1));
        const int wid = (int)((unsigned)threadIdx.x / (unsigned)ws);
        if (tl == 0) wpart[wid] = acc;
        __syncthreads();

        if (wid % nw == 0) {
            rstsr_argacc v;
            if (tl < nw) {
                v = wpart[(wid / nw) * nw + tl];
            } else {
                v.v = (@TIN@)0;
                v.i = RSTSR_ARG_NONE;
            }
            for (int off = nw >> 1; off > 0; off >>= 1) {
                rstsr_argacc o;
                o.v = __shfl_down_sync(__activemask(), v.v, off);
                o.i = __shfl_down_sync(__activemask(), v.i, off);
                v = ((((int)tl + off) < nw) ? rstsr_arg_comb(v, o) : v);
            }
            if (tl == 0) { RSTSR_STORE(v); }
        }
        return;
    }

    if (lane == 0) { RSTSR_STORE(acc); }
}
"#;

/// Input-vectorized arg reduction for the single-run fast path: four contiguous elements per
/// thread, four accumulator chains.
const REDUCE_ARG_VEC_IN_ENTRY: &str = r#"
@KEEP_MAP@
@ARG_ACC@
@VLOAD_HELPERS@
#define RSTSR_ARG_FOLD(ACC, VAL, IDX) do { \
    rstsr_argacc _t; \
    _t.v = (VAL); \
    _t.i = (IDX); \
    (ACC) = rstsr_arg_comb((ACC), _t); \
} while (0)

#define RSTSR_STORE(V) do { \
    if (j < n_out) { \
        if (split == 1) c[j] = (@TOUT@)((V).i == RSTSR_ARG_NONE ? n_contract : (V).i); \
        else { pval[cta * n_out + j] = (V).v; pidx[cta * n_out + j] = (V).i; } \
    } \
} while (0)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TIN@* __restrict__ pval,
    rstsr_usz* __restrict__ pidx,
    const @TIN@* __restrict__ a,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz con_run,
    rstsr_isz step,
    rstsr_keep_map con_outer,
    rstsr_keep_map keep,
    rstsr_usz split,
    rstsr_usz chunk)
{
    const rstsr_usz lane = (rstsr_usz)threadIdx.x & (@LANES@ - 1u);
    const rstsr_usz j = (rstsr_usz)blockIdx.x * @OPB@ + ((rstsr_usz)threadIdx.x >> @LOG2_LANES@);
    const rstsr_usz cta = (rstsr_usz)blockIdx.y;

    const rstsr_isz base = rstsr_keep_base(j, keep, @LANES@);
    const rstsr_usz start = cta * chunk;
    const rstsr_usz end = (start + chunk < n_contract) ? (start + chunk) : n_contract;

    rstsr_argacc acc0, acc1, acc2, acc3;
    acc0.v = (@TIN@)0; acc1.v = (@TIN@)0; acc2.v = (@TIN@)0; acc3.v = (@TIN@)0;
    acc0.i = RSTSR_ARG_NONE; acc1.i = RSTSR_ARG_NONE; acc2.i = RSTSR_ARG_NONE; acc3.i = RSTSR_ARG_NONE;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        rstsr_usz m = start;
        const rstsr_usz tile = (rstsr_usz)@LANES@ * 4u;
        for (; m + tile <= end; m += tile) {
            const rstsr_usz idx = m + lane * 4u;
            rstsr_v4 v = rstsr_load4(ap + idx);
            RSTSR_ARG_FOLD(acc0, v.v[0], idx);
            RSTSR_ARG_FOLD(acc1, v.v[1], idx + 1u);
            RSTSR_ARG_FOLD(acc2, v.v[2], idx + 2u);
            RSTSR_ARG_FOLD(acc3, v.v[3], idx + 3u);
        }
        for (rstsr_usz t = m + lane; t < end; t += @LANES@) {
            RSTSR_ARG_FOLD(acc0, ap[t], t);
        }
    }
    rstsr_argacc acc = rstsr_arg_comb(rstsr_arg_comb(acc0, acc1), rstsr_arg_comb(acc2, acc3));

    __syncwarp();
    const int ws = warpSize;
    for (int off = (@LANES@ <= 32 ? (@LANES@ >> 1) : (ws >> 1)); off > 0; off >>= 1) {
        rstsr_argacc other;
        other.v = __shfl_down_sync(__activemask(), acc.v, off);
        other.i = __shfl_down_sync(__activemask(), acc.i, off);
        acc = ((((rstsr_usz)off + lane) < @LANES@) ? rstsr_arg_comb(acc, other) : acc);
    }

    const int nw = @LANES@ / ws;
    if (@LANES@ > 32 && nw > 1) {
        __shared__ rstsr_argacc wpart[@MAXW@];
        const int tl = (int)((unsigned)threadIdx.x & (unsigned)(ws - 1));
        const int wid = (int)((unsigned)threadIdx.x / (unsigned)ws);
        if (tl == 0) wpart[wid] = acc;
        __syncthreads();

        if (wid % nw == 0) {
            rstsr_argacc v;
            if (tl < nw) {
                v = wpart[(wid / nw) * nw + tl];
            } else {
                v.v = (@TIN@)0;
                v.i = RSTSR_ARG_NONE;
            }
            for (int off = nw >> 1; off > 0; off >>= 1) {
                rstsr_argacc o;
                o.v = __shfl_down_sync(__activemask(), v.v, off);
                o.i = __shfl_down_sync(__activemask(), v.i, off);
                v = ((((int)tl + off) < nw) ? rstsr_arg_comb(v, o) : v);
            }
            if (tl == 0) { RSTSR_STORE(v); }
        }
        return;
    }

    if (lane == 0) { RSTSR_STORE(acc); }
}
"#;

/// Output-vectorized arg reduction: four adjacent outputs per thread, one 16-byte load per
/// contracted element (single-run fast path).
const REDUCE_ARG_VEC_OUT_ENTRY: &str = r#"
@KEEP_MAP@
@ARG_ACC@
@VLOAD_HELPERS@

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TIN@* __restrict__ pval,
    rstsr_usz* __restrict__ pidx,
    const @TIN@* __restrict__ a,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz con_run,
    rstsr_isz step,
    rstsr_keep_map con_outer,
    rstsr_keep_map keep,
    rstsr_usz split,
    rstsr_usz chunk)
{
    const rstsr_usz j0 = ((rstsr_usz)blockIdx.x * @OPB@ + (rstsr_usz)threadIdx.x) * 4u;
    const rstsr_usz cta = (rstsr_usz)blockIdx.y;
    if (j0 >= n_out) return;

    const rstsr_isz base = rstsr_keep_base(j0, keep, 1u);
    const rstsr_usz start = cta * chunk;
    const rstsr_usz end = (start + chunk < n_contract) ? (start + chunk) : n_contract;

    rstsr_argacc acc0, acc1, acc2, acc3;
    acc0.v = (@TIN@)0; acc1.v = (@TIN@)0; acc2.v = (@TIN@)0; acc3.v = (@TIN@)0;
    acc0.i = RSTSR_ARG_NONE; acc1.i = RSTSR_ARG_NONE; acc2.i = RSTSR_ARG_NONE; acc3.i = RSTSR_ARG_NONE;
    if (start < end) {
        const @TIN@* ap = a + base;
        for (rstsr_usz m = start; m < end; ++m) {
            rstsr_v4 v = rstsr_load4(ap + (rstsr_isz)m * step);
            rstsr_argacc t0, t1, t2, t3;
            t0.v = v.v[0]; t0.i = m;
            t1.v = v.v[1]; t1.i = m;
            t2.v = v.v[2]; t2.i = m;
            t3.v = v.v[3]; t3.i = m;
            acc0 = rstsr_arg_comb(acc0, t0);
            acc1 = rstsr_arg_comb(acc1, t1);
            acc2 = rstsr_arg_comb(acc2, t2);
            acc3 = rstsr_arg_comb(acc3, t3);
        }
    }
    if (split == 1) {
        c[j0 + 0] = (@TOUT@)(acc0.i == RSTSR_ARG_NONE ? n_contract : acc0.i);
        c[j0 + 1] = (@TOUT@)(acc1.i == RSTSR_ARG_NONE ? n_contract : acc1.i);
        c[j0 + 2] = (@TOUT@)(acc2.i == RSTSR_ARG_NONE ? n_contract : acc2.i);
        c[j0 + 3] = (@TOUT@)(acc3.i == RSTSR_ARG_NONE ? n_contract : acc3.i);
    } else {
        const rstsr_usz o = cta * n_out + j0;
        pval[o + 0] = acc0.v; pval[o + 1] = acc1.v; pval[o + 2] = acc2.v; pval[o + 3] = acc3.v;
        pidx[o + 0] = acc0.i; pidx[o + 1] = acc1.i; pidx[o + 2] = acc2.i; pidx[o + 3] = acc3.i;
    }
}
"#;

/// Combine the per-slice `(value, index)` partials in CTA order, then write the index.
const REDUCE_ARG_COMBINE: &str = r#"
@ARG_ACC@

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    const @TIN@* __restrict__ pval,
    const rstsr_usz* __restrict__ pidx,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz split)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (j >= n_out) return;
    rstsr_argacc acc;
    acc.v = (@TIN@)0;
    acc.i = RSTSR_ARG_NONE;
    for (rstsr_usz cta = 0; cta < split; ++cta) {
        rstsr_argacc t;
        t.v = pval[cta * n_out + j];
        t.i = pidx[cta * n_out + j];
        acc = rstsr_arg_comb(acc, t);
    }
    c[j] = (@TOUT@)(acc.i == RSTSR_ARG_NONE ? n_contract : acc.i);
}
"#;

/// Warp-per-output combine for a short split output.
const REDUCE_ARG_COMBINE_WARP: &str = r#"
@ARG_ACC@

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    const @TIN@* __restrict__ pval,
    const rstsr_usz* __restrict__ pidx,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz split)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x;
    const int lane = (int)((unsigned)threadIdx.x & 31u);
    rstsr_argacc acc;
    acc.v = (@TIN@)0;
    acc.i = RSTSR_ARG_NONE;
    for (rstsr_usz cta = (rstsr_usz)lane; cta < split; cta += 32u) {
        rstsr_argacc t;
        t.v = pval[cta * n_out + j];
        t.i = pidx[cta * n_out + j];
        acc = rstsr_arg_comb(acc, t);
    }
    for (int off = 16; off > 0; off >>= 1) {
        rstsr_argacc o;
        o.v = __shfl_down_sync(RSTSR_WARP_MASK, acc.v, off);
        o.i = __shfl_down_sync(RSTSR_WARP_MASK, acc.i, off);
        acc = ((lane + off < 32) ? rstsr_arg_comb(acc, o) : acc);
    }
    if (lane == 0) c[j] = (@TOUT@)(acc.i == RSTSR_ARG_NONE ? n_contract : acc.i);
}
"#;

/// Coordinate-decomposition entry for the unraveled arg reductions: one thread per output.
const ARG_COORDS_ENTRY: &str = r#"
extern "C" __global__ void rstsr_arg_coords(
    const rstsr_usz* __restrict__ out_ptrs,
    const rstsr_usz* __restrict__ idx,
    int rank,
    const rstsr_usz* __restrict__ shape,
    rstsr_usz n_out)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (j >= n_out) return;
    rstsr_usz rem = idx[j];
    for (int d = rank - 1; d >= 0; --d) {
        const rstsr_usz coord = rem % shape[d];
        rem /= shape[d];
        reinterpret_cast<rstsr_usz*>(out_ptrs[d])[j] = coord;
    }
}
"#;

/// Vector eligibility for arg reductions: the input dtype supplies the vector load; the output
/// is an index, so only the input side needs to be float/double.
fn arg_vec_mode(plan: &ReducePlanK, offset_a: usize, offset_c: usize, tin: &str) -> VecMode {
    if tin != "float" && tin != "double" {
        return VecMode::Scalar;
    }
    if plan.n_contract < 4 || plan.con_run != plan.n_contract {
        return VecMode::Scalar;
    }
    let keep = &plan.keep;
    let ndim = keep.ndim as usize;
    if offset_a % 4 != 0 || offset_c % 4 != 0 {
        return VecMode::Scalar;
    }
    if plan.con_step == 1 && plan.chunk % 4 == 0 && (0..ndim).all(|i| keep.stride[i] % 4 == 0) {
        return VecMode::Input;
    }
    if plan.lanes == 1
        && plan.n_out >= 2048
        && ndim >= 1
        && keep.shape[0] % 4 == 0
        && keep.stride[0] == 1
        && (1..ndim).all(|i| keep.stride[i] % 4 == 0)
        && plan.con_step % 4 == 0
    {
        return VecMode::Output;
    }
    VecMode::Scalar
}

/// Launch one arg policy for a plan from [`super::reduce_plan::classify_reduce_k_ordered`].
pub(crate) fn reduce_arg_launch<TIn, TOut>(
    device: &DeviceCuda,
    op: ArgOp,
    c: &mut CudaBuffer<MaybeUninit<TOut>>,
    lc: &Layout<IxD>,
    a: &CudaBuffer<TIn>,
    las: &Layout<IxD>,
    plan: &ReducePlanK,
) -> Result<()>
where
    TIn: CudaDType,
    TOut: CudaDType,
{
    let ReducePlanK { lanes, block, n_contract, con_run, con_step, con_outer, n_out, keep, split, chunk, .. } = *plan;

    if n_out == 0 || n_contract == 0 {
        return Ok(());
    }

    let vec_mode = arg_vec_mode(plan, las.offset(), lc.offset(), TIn::CNAME);
    let vec_code = match vec_mode {
        VecMode::Scalar => "0",
        VecMode::Input => "I",
        VecMode::Output => "O",
    };
    let grid_blocks = match vec_mode {
        VecMode::Output => plan.grid_blocks().div_ceil(4),
        _ => plan.grid_blocks(),
    };
    // Output vectors quarter the output groups; on split launches, double the split to restore
    // resident block count (probe: 8x16 beats 8x8 on the 16M-element cases).
    let (split, chunk) = if vec_mode == VecMode::Output && split > 1 {
        // Quartered output groups need a larger split to keep enough resident blocks on f32,
        // where the split kernel is compute-bound; f64 is already memory-bound.
        let factor = if TIn::CNAME == "float" { 2 } else { 1 };
        let s = split * factor;
        (s, n_contract.div_ceil(s as usize))
    } else {
        (split, chunk)
    };
    if grid_blocks > u32::MAX as usize {
        rstsr_raise!(UnImplemented, "{backend} {}: grid exceeds u32", op.name())?;
    }
    if !lanes.is_power_of_two() || block % lanes != 0 {
        rstsr_raise!(InvalidLayout, "{backend} {}: plan has lanes={lanes}, block={block}", op.name())?;
    }

    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;

    let name = format!("rstsr_{}", op.name());
    let map_w = map_width(&[&con_outer, &keep]);
    let unroll = if chunk >= 4 * lanes as usize { 4 } else { 1 };
    let disc = format!("{name}|{}|{}|L{lanes}|B{block}|U{unroll}|W{map_w}|V{vec_code}", TIn::CNAME, TOut::CNAME);

    let mut includes: Vec<&'static str> = TIn::INCLUDES.to_vec();
    for inc in TOut::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }

    let opb = plan.outputs_per_block.to_string();
    let lanes_s = lanes.to_string();
    let log2_s = lanes.trailing_zeros().to_string();
    let maxw_s = MAX_WARPS.to_string();
    let unroll_s = unroll.to_string();
    let block_s = block.to_string();

    let keep_map = keep_map_struct(map_w);
    let f = reduce_unary_function(device, &name, &disc, &includes, || {
        let common: [(&str, &str); 13] = [
            ("@ARG_ACC@", ARG_ACC_PREAMBLE),
            ("@KEEP_MAP@", &keep_map),
            ("@NAN_GUARD@", op.nan_guard()),
            ("@NAME@", name.as_str()),
            ("@CMP@", op.cmp()),
            ("@TIN@", TIn::CNAME),
            ("@TOUT@", TOut::CNAME),
            ("@LANES@", lanes_s.as_str()),
            ("@LOG2_LANES@", log2_s.as_str()),
            ("@OPB@", opb.as_str()),
            ("@BLOCK@", block_s.as_str()),
            ("@MAXW@", maxw_s.as_str()),
            ("@UNROLL@", unroll_s.as_str()),
        ];
        match vec_mode {
            VecMode::Scalar => render_for(REDUCE_ARG_ENTRY, &common),
            VecMode::Input => {
                let helpers = vload_helpers(TIn::CNAME, false);
                let mut subs = common.to_vec();
                subs.push(("@VLOAD_HELPERS@", helpers.as_str()));
                render_for(REDUCE_ARG_VEC_IN_ENTRY, &subs)
            },
            VecMode::Output => {
                let helpers = vload_helpers(TIn::CNAME, false);
                render_for(REDUCE_ARG_VEC_OUT_ENTRY, &[
                    ("@ARG_ACC@", ARG_ACC_PREAMBLE),
                    ("@KEEP_MAP@", &keep_map),
                    ("@NAN_GUARD@", op.nan_guard()),
                    ("@NAME@", name.as_str()),
                    ("@CMP@", op.cmp()),
                    ("@TIN@", TIn::CNAME),
                    ("@TOUT@", TOut::CNAME),
                    ("@OPB@", opb.as_str()),
                    ("@VLOAD_HELPERS@", &helpers),
                ])
            },
        }
    })?;

    // SAFETY: `MaybeUninit<TOut>` and `TOut` are layout-identical; the kernel writes every visited
    // element (exactly once per `j < n_out`) and `c` holds `n_out`.
    let c_typed: &mut CudaBuffer<TOut> =
        unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<TOut>> as *mut CudaBuffer<TOut>) };

    let (partial_v, partial_i) = if split > 1 {
        let len = split as usize * n_out;
        (Some(CudaBuffer::<TIn>::new_f(exec, len)?), Some(CudaBuffer::<usize>::new_f(exec, len)?))
    } else {
        (None, None)
    };

    crate::kernel::FlatLaunch::new(exec, &f, grid_blocks)
        .arg_ptr(c_typed, lc.offset())
        .arg_ptr_opt(partial_v.as_ref(), 0)
        .arg_ptr_opt(partial_i.as_ref(), 0)
        .arg_ptr(a, las.offset())
        .arg_usize(n_out)
        .arg_usize(n_contract)
        .arg_usize(con_run)
        .arg_bytes(&con_step.to_ne_bytes())
        .arg_bytes(&con_outer.packed(map_w))
        .arg_bytes(&keep.packed(map_w))
        .arg_usize(split as usize)
        .arg_usize(chunk)
        .explicit_shape((grid_blocks as u32, split, 1), (block, 1, 1))
        .launch()?;

    if let (Some(pv), Some(pi)) = (partial_v.as_ref(), partial_i.as_ref()) {
        let (combine_blocks, combine_threads, warp_combine) = combine_geometry(op.name(), n_out, split)?;
        let name2 = format!("{}_combine", op.name());
        let disc2 = format!(
            "{name2}|{}|{}|B{block}|{}|V{vec_code}",
            TIn::CNAME,
            TOut::CNAME,
            if warp_combine { "W" } else { "T" }
        );
        let f2 = reduce_unary_function(device, &name2, &disc2, &includes, || {
            let template = if warp_combine { REDUCE_ARG_COMBINE_WARP } else { REDUCE_ARG_COMBINE };
            render_for(template, &[
                ("@ARG_ACC@", ARG_ACC_PREAMBLE),
                ("@NAN_GUARD@", op.nan_guard()),
                ("@NAME@", name2.as_str()),
                ("@CMP@", op.cmp()),
                ("@TIN@", TIn::CNAME),
                ("@TOUT@", TOut::CNAME),
            ])
        })?;
        crate::kernel::FlatLaunch::new(exec, &f2, combine_blocks)
            .arg_ptr(c_typed, lc.offset())
            .arg_ptr(pv, 0)
            .arg_ptr(pi, 0)
            .arg_usize(n_out)
            .arg_usize(n_contract)
            .arg_usize(split as usize)
            .explicit_shape((combine_blocks as u32, 1, 1), (combine_threads, 1, 1))
            .launch()?;
    }

    let _go = crate::kernel::order_output(c, exec)?;
    Ok(())
}

/// Launch the coordinate-decomposition kernel for a raveled index buffer.
///
/// `idx` holds one caller-order C-order raveled index per output; `las` is the reduced layout in
/// the caller's axis order; `out[d]` receives coordinate `d`. The caller allocates `out` and skips
/// this function when `n_out == 0`.
pub(crate) fn reduce_arg_coords_launch(
    device: &DeviceCuda,
    idx: &CudaBuffer<usize>,
    las: &Layout<IxD>,
    out: &mut [&mut CudaBuffer<usize>],
) -> Result<()> {
    let n_out = idx.len();
    if n_out == 0 || out.is_empty() {
        return Ok(());
    }
    rstsr_assert_eq!(
        out.len(),
        las.ndim(),
        InvalidValue,
        "{backend} unraveled arg: expected {} coordinate buffers, got {}",
        las.ndim(),
        out.len()
    )?;
    let exec = device.stream();
    let function =
        reduce_unary_function(device, "rstsr_arg_coords", "arg_coords", &[], || ARG_COORDS_ENTRY.to_string())?;

    let mut order_in = Vec::with_capacity(out.len());
    let mut ptrs = Vec::with_capacity(out.len());
    for buf in out.iter() {
        let buf: &CudaBuffer<usize> = buf;
        order_in.push(crate::kernel::order_input(buf, exec)?);
        ptrs.push(buf.device_ptr_on(exec) as u64);
    }
    let mut bytes = Vec::with_capacity(ptrs.len() * 8);
    for ptr in ptrs {
        bytes.extend_from_slice(&ptr.to_ne_bytes());
    }
    let table = KernelScratch::new(exec, &bytes)?;

    let las_f = FlatLayout::of(las);
    let pack = LayoutPack::new(exec, &[(&las_f, true)])?;
    let grid = crate::kernel::checked_grid(n_out)?;
    crate::kernel::FlatLaunch::new(exec, &function, n_out)
        .arg_u64(table.ptr_at(0))
        .arg_buf(idx)
        .arg_i32(las.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_usize(n_out)
        .explicit_shape((grid, 1, 1), (crate::kernel::BLOCK, 1, 1))
        .launch()?;

    let mut order_out = Vec::with_capacity(out.len());
    for buf in out.iter() {
        let buf: &CudaBuffer<usize> = buf;
        order_out.push(crate::kernel::order_output(buf, exec)?);
    }
    drop(order_out);
    drop(order_in);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coordinate kernel is static source: it must name the entry and keep the caller-order
    /// decomposition loop, with no unsubstituted template tokens.
    #[test]
    fn arg_coords_source_is_complete() {
        let src = render_for(ARG_COORDS_ENTRY, &[]);
        assert!(!src.contains('@'), "unsubstituted token in coordinate kernel");
        assert!(src.contains("void rstsr_arg_coords("));
        assert!(src.contains("const rstsr_usz* __restrict__ out_ptrs"));
        assert!(src.contains("const rstsr_usz* __restrict__ idx"));
        assert!(src.contains("rstsr_usz rem = idx[j];"));
        assert!(src.contains("for (int d = rank - 1; d >= 0; --d)"));
        assert!(src.contains("reinterpret_cast<rstsr_usz*>(out_ptrs[d])[j] = coord;"));
    }

    /// Each policy's comparison and guard must be the pair that matches the CPU, not a plausible
    /// pair: `nanargmax` compares with `>` and skips NaN, `argmax` compares with `>` and does not.
    #[test]
    fn policies_match_the_cpu() {
        assert_eq!(ArgOp::Max.cmp(), ">");
        assert_eq!(ArgOp::Min.cmp(), "<");
        assert_eq!(ArgOp::NanMax.cmp(), ">");
        assert_eq!(ArgOp::NanMin.cmp(), "<");
        assert!(!ArgOp::Max.skips_nan() && !ArgOp::Min.skips_nan());
        assert!(ArgOp::NanMax.skips_nan() && ArgOp::NanMin.skips_nan());
        // A plain policy's guard must not mention NaN at all: skipping it would make
        // `argmax([NaN, 5])` return 1 where the CPU returns 0.
        assert!(!ArgOp::Max.nan_guard().contains("b.v"), "{}", ArgOp::Max.nan_guard());
        assert!(ArgOp::NanMax.nan_guard().contains("b.v != b.v"));
    }

    /// Every token in the template must be substituted — an unsubstituted one reaches NVRTC and
    /// fails at launch, on hardware, not here.
    #[test]
    fn every_token_is_substituted() {
        let subs = [
            "@ARG_ACC@",
            "@KEEP_MAP@",
            "@NAN_GUARD@",
            "@NAME@",
            "@CMP@",
            "@TIN@",
            "@TOUT@",
            "@LANES@",
            "@LOG2_LANES@",
            "@OPB@",
            "@BLOCK@",
            "@MAXW@",
            "@UNROLL@",
            "@VLOAD_HELPERS@",
        ];
        for template in [REDUCE_ARG_VEC_IN_ENTRY, REDUCE_ARG_VEC_OUT_ENTRY] {
            let bytes = template.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'@' {
                    if let Some(j) = template[i + 1..].find('@') {
                        let tok = &template[i..i + j + 2];
                        assert!(subs.contains(&tok), "vector template uses {tok}, which is not substituted");
                        i += j + 2;
                        continue;
                    }
                }
                i += 1;
            }
        }
        let bytes = REDUCE_ARG_ENTRY.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'@' {
                if let Some(j) = REDUCE_ARG_ENTRY[i + 1..].find('@') {
                    let tok = &REDUCE_ARG_ENTRY[i..i + j + 2];
                    assert!(subs.contains(&tok), "template uses {tok}, which is not substituted");
                    i += j + 2;
                    continue;
                }
            }
            i += 1;
        }
    }

    /// Render the source the way the launcher does, for every policy, and check the result is a
    /// complete program rather than a template with holes in it.
    ///
    /// This is the local half of what NVRTC does at launch: the previous kernel in this crate
    /// (`reduce_pair`) was rejected on its first hardware run because a macro body named a variable
    /// the macro did not have, which no amount of token counting would have caught. Rendering and
    /// asserting on the *text* is the cheap version of that round trip.
    #[test]
    fn rendered_source_is_complete() {
        for (op, cmp, guard) in [
            (ArgOp::Max, ">", "if (0) { return a; }"),
            (ArgOp::Min, "<", "if (0) { return a; }"),
            (ArgOp::NanMax, ">", "if (b.v != b.v) { return a; }"),
            (ArgOp::NanMin, "<", "if (b.v != b.v) { return a; }"),
        ] {
            let keep_map = keep_map_struct(4);
            let src = render_for(REDUCE_ARG_ENTRY, &[
                ("@ARG_ACC@", ARG_ACC_PREAMBLE),
                ("@KEEP_MAP@", &keep_map),
                ("@NAN_GUARD@", op.nan_guard()),
                ("@NAME@", &format!("rstsr_{}", op.name())),
                ("@CMP@", op.cmp()),
                ("@TIN@", "double"),
                ("@TOUT@", "unsigned long long"),
                ("@LANES@", "256"),
                ("@LOG2_LANES@", "8"),
                ("@OPB@", "1"),
                ("@BLOCK@", "256"),
                ("@MAXW@", "8"),
                ("@UNROLL@", "4"),
            ]);
            assert!(!src.contains('@'), "{}: unsubstituted token left in the source", op.name());
            assert_eq!(src.matches(guard).count(), 1, "{}: guard", op.name());
            assert_eq!(op.cmp(), cmp);
            // One definition and one fold-macro definition, three chain-combine uses, three
            // fallback-loop uses (source text keeps the `#else` arm), and two butterfly stages.
            assert_eq!(src.matches("rstsr_arg_comb(").count(), 10, "{}: combine sites", op.name());
            // The empty state must be defined before its first use.
            let def = src.find("#define RSTSR_ARG_NONE").unwrap();
            let first_use = src.find("acc.i = RSTSR_ARG_NONE").unwrap();
            assert!(def < first_use, "{}: RSTSR_ARG_NONE used before it is defined", op.name());

            let subs = [
                ("@ARG_ACC@", ARG_ACC_PREAMBLE),
                ("@NAN_GUARD@", op.nan_guard()),
                ("@NAME@", &format!("rstsr_{}_combine", op.name())),
                ("@CMP@", op.cmp()),
                ("@TIN@", "double"),
                ("@TOUT@", "unsigned long long"),
            ];
            for template in [REDUCE_ARG_COMBINE, REDUCE_ARG_COMBINE_WARP] {
                assert!(!render_for(template, &subs).contains('@'), "{}: unsubstituted token in combine", op.name());
            }
            assert!(render_for(REDUCE_ARG_COMBINE, &subs).contains("cta < split"), "{}: combine loop", op.name());
        }
    }

    #[test]
    fn rendered_vector_sources_are_complete() {
        for (op, cmp, guard) in [
            (ArgOp::Max, ">", "if (0) { return a; }"),
            (ArgOp::Min, "<", "if (0) { return a; }"),
            (ArgOp::NanMax, ">", "if (b.v != b.v) { return a; }"),
            (ArgOp::NanMin, "<", "if (b.v != b.v) { return a; }"),
        ] {
            for tin in ["float", "double"] {
                let keep_map = keep_map_struct(2);
                let helpers = vload_helpers(tin, false);
                let vin = render_for(REDUCE_ARG_VEC_IN_ENTRY, &[
                    ("@ARG_ACC@", ARG_ACC_PREAMBLE),
                    ("@KEEP_MAP@", &keep_map),
                    ("@NAN_GUARD@", op.nan_guard()),
                    ("@NAME@", &format!("rstsr_{}", op.name())),
                    ("@CMP@", op.cmp()),
                    ("@TIN@", tin),
                    ("@TOUT@", "unsigned long long"),
                    ("@LANES@", "64"),
                    ("@LOG2_LANES@", "6"),
                    ("@OPB@", "4"),
                    ("@MAXW@", "8"),
                    ("@VLOAD_HELPERS@", &helpers),
                ]);
                assert!(!vin.contains('@'), "{} {tin}: unresolved token in input vector", op.name());
                assert_eq!(vin.matches(guard).count(), 1, "{}: guard", op.name());
                assert_eq!(op.cmp(), cmp);
                assert!(vin.contains("rstsr_load4") && vin.contains("RSTSR_ARG_FOLD"));

                let vout = render_for(REDUCE_ARG_VEC_OUT_ENTRY, &[
                    ("@ARG_ACC@", ARG_ACC_PREAMBLE),
                    ("@KEEP_MAP@", &keep_map),
                    ("@NAN_GUARD@", op.nan_guard()),
                    ("@NAME@", &format!("rstsr_{}", op.name())),
                    ("@CMP@", op.cmp()),
                    ("@TIN@", tin),
                    ("@TOUT@", "unsigned long long"),
                    ("@OPB@", "256"),
                    ("@VLOAD_HELPERS@", &helpers),
                ]);
                assert!(!vout.contains('@'), "{} {tin}: unresolved token in output vector", op.name());
                assert_eq!(vout.matches(guard).count(), 1, "{}: guard", op.name());
                assert!(vout.contains("rstsr_load4"));
            }
        }
    }
}
