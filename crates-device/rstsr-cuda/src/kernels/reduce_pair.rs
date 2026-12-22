//! Two-slot unary reductions: `var`/`std` here, the arg family next.
//!
//! # Why a second entry point rather than a second accumulator in [`super::reduce_unary`]
//!
//! Those nine rows fold into **one** value, and their generated source is the thing that currently
//! passes on hardware. Threading an optional second register through that template — a declaration,
//! a fold statement, a shuffle, a shared slot, and a different writer, each expanding to nothing
//! for ten of the twelve rows — would make the reviewed source of the working rows depend on a
//! decision that only matters for the other two. The plan is shared verbatim; the body is not; so
//! this is a second entry point, exactly as `reduce_unary` itself is a second entry point beside
//! `reduce`.
//!
//! # What the pair actually is
//!
//! `var` needs `(Σx, Σ|x|²)` in one pass, because the CPU computes `Σ|x|²/n − |mean|²` in one pass
//! and a second pass would double the bytes read for an op that is memory-bound. The two slots are
//! **independent**: both fold with `+`, both combine with `+`, and the only interaction is at the
//! writer, where the mean has to be formed before squaring it. That is what makes this cheap — no
//! lexicographic combine, no joint decision inside the tree.
//!
//! ```text
//! op    INIT1  INIT2  FOLD1(A,X)  FOLD2(A2,X)      COMB1   COMB2   POST(V, V2)
//! var   0      0      A + X       A2 + |x|^2        A + B   A + B   V2/n - |V/n|^2
//! std   0      0      A + X       A2 + |x|^2        A + B   A + B   sqrt(V2/n - |V/n|^2)
//! ```
//!
//! `n` is `n_contract`, the same divisor the CPU uses (`layout_axes.size()`).
//!
//! # One accumulator type for both slots
//!
//! The CPU accumulates `(T, T::Real)`: a complex `Σx` beside a real `Σ|x|²`. Here both slots are
//! the accumulator's one type, and a complex operand's second slot holds `(|x|², 0)` — an exactly
//! zero imaginary part, which every fold and combine preserves, so `rstsr_re` drops it at the
//! writer without a second accumulator type, a second template or a second partial buffer. The
//! result is `T::Real`, as on the CPU (`Σx²/n − |Σx/n|²`), and for a real operand the two slots
//! coincide as they always did.
//!
//! The slot bodies therefore name no type: `rstsr_cabs2`, `rstsr_cdiv_count`, `rstsr_re` and
//! `rstsr_abs2` are overloaded by the complex header, exactly as `l2_norm`'s fold is. The one place
//! that does need the accumulator's identity is the scratch buffer, whose element type must be the
//! accumulator's and not the output's, so the launcher takes `TAcc` as a type parameter.
//!
//! The empty-input fill is `NaN`, matching the CPU: `0/0 − 0` is `NaN`, so `var([])` is `NaN`
//! rather than an uninitialised read. Same convention as `mean`.
//!
//! The shuffle goes through the same `RSTSR_SHFL` macro pair as the unary kernel: a struct
//! accumulator moves as two real halves.
//!
//! # The tree
//!
//! Identical shape to [`super::reduce_unary`]: warp butterfly, then a shared stage only when
//! `LANES > warpSize`. Both slots take part in both stages. The guard rule from there applies here
//! too — threads past `n_out` must not `return`, and lanes past `n_contract` keep the identity
//! (zero for both slots of an addition), which is what makes the tail block harmless.

use crate::backend::BACKEND_LOWER as backend;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::Arc;

use cudarc::driver::CudaFunction;

use super::reduce_plan::{keep_map_struct, map_width, ReducePlanK, BLOCK};
use super::reduce_unary::{combine_geometry, reduce_unary_function};
use crate::dtype::CudaDType;
use crate::kernels::reduce_unary::ReduceAcc;
use crate::prelude_dev::*;

/// Largest number of warps a block can contain, assuming a warp is at least 32 lanes.
const MAX_WARPS_PER_BLOCK: usize = BLOCK / 32;

/// The reduction to perform. One variant per row of the table in the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PairOp {
    Var,
    Std,
}

impl PairOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Var => "var",
            Self::Std => "std",
        }
    }

    /// `A = FOLD1(A, X)`. `X` is already the accumulator type — the loader casts once.
    fn fold(self) -> &'static str {
        match self {
            Self::Var | Self::Std => "((A) + (X))",
        }
    }

    /// `A = FOLD2(A, X)`, where `A` is the *second* accumulator: the squared magnitude, in the
    /// accumulator's own type. `rstsr_cabs2` is `x*x` for a real operand and `|x|² + 0i` for a
    /// complex one, whose imaginary part stays exactly zero through the fold and the combine.
    fn fold2(self) -> &'static str {
        match self {
            Self::Var | Self::Std => "((A) + rstsr_cabs2(X))",
        }
    }

    fn comb(self) -> &'static str {
        match self {
            Self::Var | Self::Std => "((A) + (B))",
        }
    }

    /// The second slot's combine. **Delegates** to [`Self::comb`] because the separable rows use
    /// one operation for both slots; a *joint* combine (the arg family) cannot share this and needs
    /// its own tree.
    fn comb2(self) -> &'static str {
        self.comb()
    }

    /// `@TOUT@` value from the finished pair. Applied once, at the writer.
    ///
    /// `Σx²/n − |Σx/n|²`, which is the CPU's `acc_2/size_2 − (mean * mean.conj()).re` exactly: the
    /// helpers divide and take the modulus in whatever type they are handed, so the mean is formed
    /// once per term and the second slot's exact zero imaginary part drops out of `rstsr_re`.
    fn post(self) -> &'static str {
        match self {
            Self::Var => {
                "(rstsr_re(rstsr_cdiv_count((V2), n_contract)) \
                  - rstsr_abs2(rstsr_cdiv_count((V), n_contract)))"
            },
            Self::Std => {
                "sqrt(rstsr_re(rstsr_cdiv_count((V2), n_contract)) \
                  - rstsr_abs2(rstsr_cdiv_count((V), n_contract)))"
            },
        }
    }
}

const REDUCE_PAIR_ENTRY: &str = r#"
@KEEP_MAP@
#define RSTSR_SHFL_SCALAR(M, V, O) __shfl_down_sync((M), (V), (O))
#define RSTSR_SHFL_COMPLEX(M, V, O) rstsr_cshfl_down((M), (V), (O))
#define RSTSR_SHFL(M, V, O) (@SHFL@(M, V, O))
#define RSTSR_INIT1       (@INIT@)
#define RSTSR_INIT2       (@INIT2@)
#define RSTSR_FOLD1(A, X) (@FOLD@)
#define RSTSR_FOLD2(A, X) (@FOLD2@)
#define RSTSR_COMB1(A, B) (@COMB@)
#define RSTSR_COMB2(A, B) (@COMB2@)
#define RSTSR_POST(V, V2) (@POST@)

#define RSTSR_STORE(V, V2) do { \
    if (j < n_out) { \
        if (split == 1) c[j] = (@TOUT@)RSTSR_POST(V, V2); \
        else { \
            partial[cta * n_out + j] = (V); \
            partial[split * n_out + cta * n_out + j] = (V2); \
        } \
    } \
} while (0)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TACC@* __restrict__ partial,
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

#if @UNROLL@ == 4
    @TACC@ a0 = RSTSR_INIT1, a1 = RSTSR_INIT1, a2 = RSTSR_INIT1, a3 = RSTSR_INIT1;
    @TACC@ b0 = RSTSR_INIT2, b1 = RSTSR_INIT2, b2 = RSTSR_INIT2, b3 = RSTSR_INIT2;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        if (con_run == n_contract) {
            const rstsr_usz stride = @LANES@;
            rstsr_usz m = start + lane;
            for (; m + 3u * stride < end; m += 4u * stride) {
                @TACC@ x0 = (@TACC@)ap[(rstsr_isz)m * step];
                @TACC@ x1 = (@TACC@)ap[(rstsr_isz)(m + stride) * step];
                @TACC@ x2 = (@TACC@)ap[(rstsr_isz)(m + 2u * stride) * step];
                @TACC@ x3 = (@TACC@)ap[(rstsr_isz)(m + 3u * stride) * step];
                a0 = RSTSR_FOLD1(a0, x0); b0 = RSTSR_FOLD2(b0, x0);
                a1 = RSTSR_FOLD1(a1, x1); b1 = RSTSR_FOLD2(b1, x1);
                a2 = RSTSR_FOLD1(a2, x2); b2 = RSTSR_FOLD2(b2, x2);
                a3 = RSTSR_FOLD1(a3, x3); b3 = RSTSR_FOLD2(b3, x3);
            }
            if (m < end) { @TACC@ x = (@TACC@)ap[(rstsr_isz)m * step]; a0 = RSTSR_FOLD1(a0, x); b0 = RSTSR_FOLD2(b0, x); m += stride; }
            if (m < end) { @TACC@ x = (@TACC@)ap[(rstsr_isz)m * step]; a1 = RSTSR_FOLD1(a1, x); b1 = RSTSR_FOLD2(b1, x); m += stride; }
            if (m < end) { @TACC@ x = (@TACC@)ap[(rstsr_isz)m * step]; a2 = RSTSR_FOLD1(a2, x); b2 = RSTSR_FOLD2(b2, x); }
        } else if (con_run >= @LANES@) {
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oo = rstsr_keep_offset(outer, con_outer);
                for (;;) {
                    @TACC@ x = (@TACC@)ap[(rstsr_isz)inner * step + oo];
                    a0 = RSTSR_FOLD1(a0, x); b0 = RSTSR_FOLD2(b0, x);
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
                @TACC@ x = (@TACC@)ap[off];
                a0 = RSTSR_FOLD1(a0, x); b0 = RSTSR_FOLD2(b0, x);
            }
        }
    }
    @TACC@ acc = RSTSR_COMB1(RSTSR_COMB1(a0, a1), RSTSR_COMB1(a2, a3));
    @TACC@ acc2 = RSTSR_COMB2(RSTSR_COMB2(b0, b1), RSTSR_COMB2(b2, b3));
#else
    @TACC@ acc = RSTSR_INIT1;
    @TACC@ acc2 = RSTSR_INIT2;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        if (con_run == n_contract) {
            for (rstsr_usz m = start + lane; m < end; m += @LANES@) {
                const @TACC@ x = (@TACC@)ap[(rstsr_isz)m * step];
                acc = RSTSR_FOLD1(acc, x);
                acc2 = RSTSR_FOLD2(acc2, x);
            }
        } else if (con_run >= @LANES@) {
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oo = rstsr_keep_offset(outer, con_outer);
                for (;;) {
                    const @TACC@ x = (@TACC@)ap[(rstsr_isz)inner * step + oo];
                    acc = RSTSR_FOLD1(acc, x);
                    acc2 = RSTSR_FOLD2(acc2, x);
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
                const @TACC@ x = (@TACC@)ap[off];
                acc = RSTSR_FOLD1(acc, x);
                acc2 = RSTSR_FOLD2(acc2, x);
            }
        }
    }
#endif

    __syncwarp();
    const int ws = warpSize;
    for (int off = (@LANES@ <= 32 ? (@LANES@ >> 1) : (ws >> 1)); off > 0; off >>= 1) {
        @TACC@ other = RSTSR_SHFL(__activemask(), acc, off);
        acc = (((rstsr_usz)off + lane < @LANES@) ? RSTSR_COMB1(acc, other) : acc);
        @TACC@ other2 = RSTSR_SHFL(__activemask(), acc2, off);
        acc2 = (((rstsr_usz)off + lane < @LANES@) ? RSTSR_COMB2(acc2, other2) : acc2);
    }

    const int nw = @LANES@ / ws;
    if (@LANES@ > 32 && nw > 1) {
        __shared__ @TACC@ wpart[@MAXW@];
        __shared__ @TACC@ wpart2[@MAXW@];
        const int tl = (int)((unsigned)threadIdx.x & (unsigned)(ws - 1));
        const int wid = (int)((unsigned)threadIdx.x / (unsigned)ws);
        if (tl == 0) { wpart[wid] = acc; wpart2[wid] = acc2; }
        __syncthreads();

        if (wid % nw == 0) {
            @TACC@ v = (tl < nw) ? wpart[(wid / nw) * nw + tl] : RSTSR_INIT1;
            @TACC@ v2 = (tl < nw) ? wpart2[(wid / nw) * nw + tl] : RSTSR_INIT2;
            for (int off = nw >> 1; off > 0; off >>= 1) {
                @TACC@ o = RSTSR_SHFL(__activemask(), v, off);
                @TACC@ o2 = RSTSR_SHFL(__activemask(), v2, off);
                v = (((int)tl + off < nw) ? RSTSR_COMB1(v, o) : v);
                v2 = (((int)tl + off < nw) ? RSTSR_COMB2(v2, o2) : v2);
            }
            if (tl == 0) { RSTSR_STORE(v, v2); }
        }
        return;
    }

    if (lane == 0) { RSTSR_STORE(acc, acc2); }
}
"#;

/// Combine the two slots of a split pair reduction, in CTA order.
const REDUCE_PAIR_COMBINE: &str = r#"
#define RSTSR_COMB1(A, B) (@COMB@)
#define RSTSR_COMB2(A, B) (@COMB2@)
#define RSTSR_POST(V, V2) (@POST@)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    const @TACC@* __restrict__ partial,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz split)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (j >= n_out) return;
    @TACC@ acc = partial[j];
    @TACC@ acc2 = partial[split * n_out + j];
    for (rstsr_usz cta = 1; cta < split; ++cta) {
        acc = RSTSR_COMB1(acc, partial[cta * n_out + j]);
        acc2 = RSTSR_COMB2(acc2, partial[split * n_out + cta * n_out + j]);
    }
    c[j] = (@TOUT@)RSTSR_POST(acc, acc2);
}
"#;

/// Warp-per-output combine for a short split output.
const REDUCE_PAIR_COMBINE_WARP: &str = r#"
#define RSTSR_SHFL_SCALAR(M, V, O) __shfl_down_sync((M), (V), (O))
#define RSTSR_SHFL_COMPLEX(M, V, O) rstsr_cshfl_down((M), (V), (O))
#define RSTSR_SHFL(M, V, O) (@SHFL@(M, V, O))
#define RSTSR_INIT1       (@INIT@)
#define RSTSR_INIT2       (@INIT2@)
#define RSTSR_COMB1(A, B) (@COMB@)
#define RSTSR_COMB2(A, B) (@COMB2@)
#define RSTSR_POST(V, V2) (@POST@)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    const @TACC@* __restrict__ partial,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz split)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x;
    const int lane = (int)((unsigned)threadIdx.x & 31u);
    @TACC@ acc = (@TACC@)(@INIT@);
    @TACC@ acc2 = (@TACC@)(@INIT2@);
    for (rstsr_usz cta = (rstsr_usz)lane; cta < split; cta += 32u) {
        acc = RSTSR_COMB1(acc, partial[cta * n_out + j]);
        acc2 = RSTSR_COMB2(acc2, partial[split * n_out + cta * n_out + j]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        @TACC@ o = RSTSR_SHFL(RSTSR_WARP_MASK, acc, off);
        @TACC@ o2 = RSTSR_SHFL(RSTSR_WARP_MASK, acc2, off);
        acc = ((lane + off < 32) ? RSTSR_COMB1(acc, o) : acc);
        acc2 = ((lane + off < 32) ? RSTSR_COMB2(acc2, o2) : acc2);
    }
    if (lane == 0) c[j] = (@TOUT@)RSTSR_POST(acc, acc2);
}
"#;

fn render(template: &str, subs: &[(&str, &str)]) -> String {
    let mut s = template.to_string();
    for (name, text) in subs {
        s = s.replace(name, text);
    }
    s
}

/// Launch a two-slot reduction for a plan produced by [`super::reduce_plan::classify_reduce_k`].
///
/// Mirrors [`super::reduce_unary::reduce_unary_launch`] argument for argument: the plan is the same
/// one. `TAcc` is a type parameter rather than an [`AccSpec`] value because the split path
/// allocates an accumulator-typed scratch buffer, and for a complex operand `TAcc` and `TOut`
/// differ.
pub(crate) fn reduce_pair_launch<TIn, TAcc, TOut>(
    device: &DeviceCuda,
    op: PairOp,
    c: &mut CudaBuffer<MaybeUninit<TOut>>,
    lc: &Layout<IxD>,
    a: &CudaBuffer<TIn>,
    las: &Layout<IxD>,
    plan: &ReducePlanK,
) -> Result<()>
where
    TIn: CudaDType,
    TAcc: CudaDType + ReduceAcc,
    TOut: CudaDType,
{
    let ReducePlanK { lanes, block, n_contract, con_run, con_step, con_outer, n_out, keep, split, chunk, .. } = *plan;

    if n_out == 0 || n_contract == 0 {
        return Ok(());
    }

    let grid_blocks = plan.grid_blocks();
    if grid_blocks > u32::MAX as usize {
        rstsr_raise!(UnImplemented, "{backend} {}: grid exceeds u32", op.name())?;
    }
    if !lanes.is_power_of_two() || block % lanes != 0 {
        rstsr_raise!(InvalidLayout, "{backend} {}: plan has lanes={lanes}, block={block}", op.name())?;
    }

    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;

    let name = format!("rstsr_reduce_pair_{}", op.name());
    let unroll = if chunk >= 4 * lanes as usize { 4 } else { 1 };
    let map_w = map_width(&[&con_outer, &keep]);
    let disc =
        format!("{name}|{}|{}|{}|L{lanes}|B{block}|U{unroll}|W{map_w}", TIn::CNAME, TAcc::SPEC.cname, TOut::CNAME);

    // A mixed-dtype instantiation may need every type's includes; the same-dtype case is a no-op.
    let mut includes: Vec<&'static str> = TIn::INCLUDES.to_vec();
    for inc in TAcc::INCLUDES.iter().copied().chain(TOut::INCLUDES.iter().copied()) {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }

    let init = TAcc::SPEC.zero;
    let opb = plan.outputs_per_block.to_string();
    let lanes_s = lanes.to_string();
    let log2_s = lanes.trailing_zeros().to_string();
    let maxw_s = MAX_WARPS_PER_BLOCK.to_string();
    let unroll_s = unroll.to_string();

    let keep_map = keep_map_struct(map_w);
    let f: Arc<CudaFunction> = reduce_unary_function(device, &name, &disc, &includes, || {
        render(REDUCE_PAIR_ENTRY, &[
            ("@KEEP_MAP@", &keep_map),
            ("@NAME@", name.as_str()),
            ("@FOLD@", op.fold()),
            ("@FOLD2@", op.fold2()),
            ("@COMB@", op.comb()),
            ("@COMB2@", op.comb2()),
            ("@POST@", op.post()),
            ("@INIT@", init),
            ("@INIT2@", init),
            ("@SHFL@", TAcc::SPEC.shfl),
            ("@TIN@", TIn::CNAME),
            ("@TACC@", TAcc::SPEC.cname),
            ("@TOUT@", TOut::CNAME),
            ("@LANES@", lanes_s.as_str()),
            ("@LOG2_LANES@", log2_s.as_str()),
            ("@OPB@", opb.as_str()),
            ("@MAXW@", maxw_s.as_str()),
            ("@UNROLL@", unroll_s.as_str()),
        ])
    })?;

    // SAFETY: `MaybeUninit<TOut>` and `TOut` are layout-identical; the kernel writes every visited
    // element (exactly once per `j < n_out`) and `c` holds `n_out`.
    let c_typed: &mut CudaBuffer<TOut> =
        unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<TOut>> as *mut CudaBuffer<TOut>) };

    let partial = if split > 1 {
        let len = 2 * split as usize * n_out;
        Some(CudaBuffer::<TAcc>::new_f(exec, len)?)
    } else {
        None
    };

    crate::kernel::FlatLaunch::new(exec, &f, grid_blocks)
        .arg_ptr(c_typed, lc.offset())
        .arg_ptr_opt(partial.as_ref(), 0)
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

    if let Some(pbuf) = partial.as_ref() {
        let (combine_blocks, combine_threads, warp_combine) = combine_geometry(op.name(), n_out, split)?;
        let name2 = format!("{}_combine", op.name());
        let disc2 = format!(
            "{name2}|{}|{}|{}|B{block}|{}",
            TIn::CNAME,
            TAcc::SPEC.cname,
            TOut::CNAME,
            if warp_combine { "W" } else { "T" }
        );
        let f2 = reduce_unary_function(device, &name2, &disc2, &includes, || {
            let template = if warp_combine { REDUCE_PAIR_COMBINE_WARP } else { REDUCE_PAIR_COMBINE };
            render(template, &[
                ("@NAME@", name2.as_str()),
                ("@COMB@", op.comb()),
                ("@COMB2@", op.comb2()),
                ("@POST@", op.post()),
                ("@INIT@", init),
                ("@INIT2@", init),
                ("@SHFL@", TAcc::SPEC.shfl),
                ("@TACC@", TAcc::SPEC.cname),
                ("@TOUT@", TOut::CNAME),
            ])
        })?;
        crate::kernel::FlatLaunch::new(exec, &f2, combine_blocks)
            .arg_ptr(c_typed, lc.offset())
            .arg_ptr(pbuf, 0)
            .arg_usize(n_out)
            .arg_usize(n_contract)
            .arg_usize(split as usize)
            .explicit_shape((combine_blocks as u32, 1, 1), (combine_threads, 1, 1))
            .launch()?;
    }

    let _go = crate::kernel::order_output(c, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row, so a new op cannot be added without the checks below seeing it.
    const ALL: [PairOp; 2] = [PairOp::Var, PairOp::Std];

    /// The two slots must fold and combine with the *same* operation, or the tree is not a valid
    /// reordering of the sequential fold.
    #[test]
    fn both_slots_use_one_operation() {
        for op in ALL {
            assert!(op.fold().contains("+"), "{}: fold must add", op.name());
            assert!(op.comb().contains("+"), "{}: comb must add", op.name());
            // The square lives in `rstsr_cabs2`, so the row itself carries no `*`.
            assert!(op.fold2().contains("rstsr_cabs2(X)"), "{}: slot 2 must square", op.name());
            assert!(op.comb2().contains("+"), "{}: slot 2 comb must add", op.name());
        }
    }

    /// The bodies of `FOLD2`/`COMB2` are pasted into `#define RSTSR_FOLD2(A, X)` / `(A, B)`, so
    /// they may name `A`, `B`, `X` and nothing else.
    ///
    /// `A2` reads like "the second accumulator" and is precisely what NVRTC rejected on the first
    /// hardware run (`identifier "A2" is undefined`, three sites). A local check, because the
    /// alternative is discovering it one round trip at a time.
    #[test]
    fn second_slot_bodies_name_only_the_macro_parameters() {
        for op in ALL {
            for (what, body) in [("fold", op.fold()), ("fold2", op.fold2()), ("comb", op.comb()), ("comb2", op.comb2())]
            {
                for bad in ["A2", "B2", "X2"] {
                    assert!(
                        !body.contains(bad),
                        "{}: {what} names `{bad}`, which is not a macro parameter: {body}",
                        op.name()
                    );
                }
            }
        }
    }

    /// `std` is `sqrt` applied to `var`'s expression and nothing else, so the two cannot drift.
    ///
    /// No extra pair of parentheses around the argument: `Var::post` already *is* a parenthesised
    /// expression, which is why this is `sqrt{}` and not `sqrt({})`.
    #[test]
    fn std_is_the_root_of_var() {
        assert_eq!(PairOp::Std.post(), format!("sqrt{}", PairOp::Var.post()));
    }

    /// The mean must be formed *from the first slot* and squared; a stray `V2/n - V*V/n/n` would
    /// still compile and would be a different (wrong) statistic.
    #[test]
    fn post_subtracts_the_squared_mean() {
        let p = PairOp::Var.post();
        assert!(p.contains("rstsr_cdiv_count((V2), n_contract)"), "mean square over n: {p}");
        assert!(p.contains("rstsr_abs2(rstsr_cdiv_count((V), n_contract))"), "squared mean: {p}");
    }

    /// Neither slot's text may name a type: the rows are shared by a real operand (both slots its
    /// own type) and a complex one (both slots the pair). A `(@TACC@)` cast would make the complex
    /// instantiation uncompilable, which is what the first hardware run would have reported.
    #[test]
    fn rows_are_type_free() {
        for op in ALL {
            for (what, body) in [("fold2", op.fold2()), ("post", op.post())] {
                assert!(!body.contains("@TACC@"), "{}: {what} names the accumulator type: {body}", op.name());
            }
        }
    }

    /// Every token the template uses must be substituted, or the source fails inside NVRTC on a
    /// rented GPU instead of here.
    #[test]
    fn every_token_is_substituted() {
        let acc = <f64 as crate::kernels::reduce_unary::ReduceAcc>::SPEC;
        let keep_map = keep_map_struct(4);
        let src = render(REDUCE_PAIR_ENTRY, &[
            ("@KEEP_MAP@", &keep_map),
            ("@NAME@", "k"),
            ("@FOLD@", PairOp::Var.fold()),
            ("@FOLD2@", PairOp::Var.fold2()),
            ("@COMB@", PairOp::Var.comb()),
            ("@COMB2@", PairOp::Var.comb2()),
            ("@POST@", PairOp::Var.post()),
            ("@INIT@", acc.zero),
            ("@INIT2@", acc.zero),
            ("@SHFL@", acc.shfl),
            ("@TIN@", "double"),
            ("@TACC@", acc.cname),
            ("@TOUT@", "double"),
            ("@LANES@", "32"),
            ("@LOG2_LANES@", "5"),
            ("@OPB@", "8"),
            ("@MAXW@", "8"),
            ("@UNROLL@", "4"),
        ]);
        assert!(!src.contains('@'), "unsubstituted token in:\n{src}");
        let src2 = render(REDUCE_PAIR_COMBINE, &[
            ("@NAME@", "k2"),
            ("@COMB@", PairOp::Var.comb()),
            ("@COMB2@", PairOp::Var.comb2()),
            ("@POST@", PairOp::Var.post()),
            ("@TACC@", acc.cname),
            ("@TOUT@", "double"),
        ]);
        assert!(!src2.contains('@'), "unsubstituted token in combine:\n{src2}");
        let _ = src.len();
    }
}
