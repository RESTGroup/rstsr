//! Unary reduction kernels: one tokenised source, one row per operator.
//!
//! # Why this is a second kernel and not a parameter of [`super::reduce`]
//!
//! `vecdot` reads two operands per element. A unary reduction reads one. The *geometry* is
//! identical — the plan from [`super::reduce_plan`] is shared verbatim — but the per-element body
//! and the argument list are not, so pretending they are one entry point would mean a null pointer
//! and a stride nobody uses. Two entries, one plan, and the unary operators share this one:
//!
//! ```text
//! op       INIT      FOLD(A, X)              COMB(A, B)    POST(V)
//! sum      0         A + X                   A + B         V
//! prod     1         A * X                   A * B         V
//! mean     0         A + X                   A + B         V / n_contract
//! l2_norm  0         A + abs2(X)             A + B         sqrt(V)
//! min      +inf/MAX  RSTSR_MIN / direct      direct       V
//! max      -inf/MIN  RSTSR_MAX / direct      direct       V
//! all      1         A & X                   A & B         V != 0
//! any      0         A | X                   A | B         V != 0
//! count_nz 0         A + (X != 0)            A + B         V
//! ```
//!
//! `all`/`any` fold into an `int` and `count_nonzero` into an `unsigned long long`, which is why
//! the accumulator travels as an [`AccSpec`] value rather than being inferred from `T`.
//!
//! `sum`, `prod` and `mean` also run with a complex accumulator (a struct: shuffled as two real
//! halves, identities constructed rather than cast, `mean` divided by a helper), and `l2_norm`
//! folds `|x|^2` into the operand's real part. The ordered rows, `all`/`any` and the counting rows
//! stay real or integer.
//!
//! # Three types, not one
//!
//! `@TIN@` is what is loaded, `@TACC@` is what the tree adds up, `@TOUT@` is what is stored. They
//! are equal for most rows, but the split is load-bearing:
//!
//! - `sum_axes_dtype`/`prod_axes_dtype`/`mean_axes_dtype` cast each loaded element once through
//!   `cast_expr_c` before the fold, which is what `into_cast` means on the CPU side. The cast is
//!   explicit rather than relying on C++'s implicit mixed-type arithmetic.
//! - `l2_norm` accumulates a *real* quantity from a possibly complex operand: `@TIN@` is the
//!   complex pair, `@TACC@` and `@TOUT@` its real part, and the fold's `rstsr_abs2` overload is
//!   what makes the same text compile for both.
//!
//! # The identity is what makes the guard safe
//!
//! Threads beyond `n_out` must not `return` — that would leave part of a warp out of the shuffles —
//! and *within* a live group, lanes at or past `n_contract` do zero iterations. Both keep
//! `acc == INIT` and take part in the tree, which is only correct because `INIT` is the operation's
//! identity: a zero cannot change a sum, an infinity cannot change a float min/max, and the exact
//! extrema cannot change an integer min/max. Any future op must satisfy the same property or the
//! tail block silently gains elements.
//!
//! # min/max are NaN-*propagating*
//!
//! The CPU folds with `ExtReal::ext_min`/`ext_max`, which propagate NaN: if either operand is
//! NaN the result is NaN. CUDA's `fmin`/`fmax` are the opposite convention — they return the
//! non-NaN operand — so the macros below add the guard. `fmin`/`fmax` are kept for
//! order-independent signed-zero handling (`minimum(-0.0, +0.0) == -0.0` in either order; the CPU
//! `ExtReal` instead resolves an exact tie by returning the second operand). Integer folds compare
//! directly and emit no float preamble. The *payload* of a NaN can differ from the CPU's, because
//! which operand is returned depends on the tree shape; that is not observable in `x != x` terms,
//! and summation order was never promised.
//!
//! # The tree
//!
//! Identical to [`super::reduce`]: an in-warp butterfly masked by `lane + off < LANES`, then — only
//! when `LANES > warpSize` — a shared-memory stage. It is duplicated rather than shared because the
//! two files differ in the body and in the argument list; if a third kernel appears, factor the
//! tree into an included source fragment before it becomes four copies.

use crate::backend::BACKEND_LOWER as backend;
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::Arc;

use super::reduce_plan::{keep_map_struct, map_width, ReducePlanK, BLOCK};
use crate::dtype::{is_int_cname, CudaDType};
use crate::kernels_ops::cast_expr_c;
use cudarc::driver::CudaFunction;
use num::Complex;

/// Largest number of warps a block can contain, assuming a warp is at least 32 lanes.
///
/// Shared with [`super::reduce_arg`], which sizes its per-warp shared array with the same bound.
pub(super) const MAX_WARPS_PER_BLOCK: usize = BLOCK / 32;

/// The strings the accumulator type contributes to the generated source.
///
/// Carried **by value** into the launcher rather than as a type parameter. A phantom `TAcc` cannot
/// be inferred at the call site — nothing in the argument list mentions it — so every caller would
/// need an explicit turbofish, and the one that forgets gets `E0283`. A value has no such problem
/// and costs a handful of `&'static str` in the launch, not in the kernel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AccSpec {
    /// C name of the accumulator — the same spelling `CudaDType::CNAME` gives this type, so the
    /// buffers and the arithmetic cannot drift apart.
    pub cname: &'static str,
    /// Identity for `min`: `+inf` for floats, the exact maximum for integers.
    pub min_init: &'static str,
    /// Identity for `max`: `-inf` for floats, the exact minimum for integers.
    pub max_init: &'static str,
    /// The tree's shuffle for this accumulator: the scalar builtin, or the two-half helper from
    /// the complex header when `cname` is a struct.
    pub shfl: &'static str,
    /// Additive identity, and the `prod`/`all` identity, including the `@TACC@` token: a struct
    /// accumulator is constructed component-wise, a scalar one is cast from `int`.
    pub zero: &'static str,
    pub one: &'static str,
}

/// Shuffle macro of an accumulator that `__shfl_down_sync` takes by value.
const SHFL_SCALAR: &str = "RSTSR_SHFL_SCALAR";
/// Shuffle macro of a complex accumulator, moved as two real halves.
const SHFL_COMPLEX: &str = "RSTSR_SHFL_COMPLEX";

impl AccSpec {
    /// Accumulator for the predicates: `all`/`any` fold into an `int`, not a `bool`, because
    /// `__shfl_down_sync` has no `bool` overload and an integer promotion in the overload set is
    /// one silent conversion more than this needs.
    pub(crate) const INT: AccSpec =
        AccSpec { cname: "int", min_init: "", max_init: "", shfl: SHFL_SCALAR, zero: SCALAR_ZERO, one: SCALAR_ONE };

    /// Accumulator for the counting rows (`count_nonzero`, `sum` over `bool`). `usize` and `u64`
    /// are both `unsigned long long` on the device, which is what `CudaDType` gives them.
    pub(crate) const U64: AccSpec = AccSpec {
        cname: "unsigned long long",
        min_init: "",
        max_init: "",
        shfl: SHFL_SCALAR,
        zero: SCALAR_ZERO,
        one: SCALAR_ONE,
    };
}

/// The accumulator types the fold table can be written in.
///
/// This exists for the identities, not for the name: NVRTC is not assumed to provide
/// `<math.h>`'s `INFINITY` without an include path. Floats and integer widths are scalar rows; the
/// complex pairs are the struct rows, which the tree moves with [`SHFL_COMPLEX`] and which `sum`,
/// `prod` and `mean` serve. `min`/`max` stay scalar, while counting uses `AccSpec::U64`.
pub(crate) trait ReduceAcc {
    const SPEC: AccSpec;
}

impl ReduceAcc for f32 {
    const SPEC: AccSpec = AccSpec {
        cname: "float",
        min_init: "(__int_as_float(0x7f800000))",
        max_init: "(__int_as_float(0xff800000))",
        shfl: SHFL_SCALAR,
        zero: SCALAR_ZERO,
        one: SCALAR_ONE,
    };
}

impl ReduceAcc for f64 {
    const SPEC: AccSpec = AccSpec {
        cname: "double",
        min_init: "(__longlong_as_double(0x7ff0000000000000LL))",
        max_init: "(__longlong_as_double(0xfff0000000000000LL))",
        shfl: SHFL_SCALAR,
        zero: SCALAR_ZERO,
        one: SCALAR_ONE,
    };
}

impl ReduceAcc for Complex<f32> {
    const SPEC: AccSpec = AccSpec {
        cname: "rstsr_c32",
        min_init: "",
        max_init: "",
        shfl: SHFL_COMPLEX,
        zero: COMPLEX_ZERO,
        one: COMPLEX_ONE,
    };
}

impl ReduceAcc for Complex<f64> {
    const SPEC: AccSpec = AccSpec {
        cname: "rstsr_c64",
        min_init: "",
        max_init: "",
        shfl: SHFL_COMPLEX,
        zero: COMPLEX_ZERO,
        one: COMPLEX_ONE,
    };
}

macro_rules! impl_integer_acc {
    ($t:ty, $name:literal, $min_init:literal, $max_init:literal) => {
        impl ReduceAcc for $t {
            const SPEC: AccSpec = AccSpec {
                cname: $name,
                min_init: $min_init,
                max_init: $max_init,
                shfl: SHFL_SCALAR,
                zero: SCALAR_ZERO,
                one: SCALAR_ONE,
            };
        }
    };
}

impl_integer_acc!(i8, "signed char", "(127)", "(-128)");
impl_integer_acc!(i16, "short", "(32767)", "(-32768)");
impl_integer_acc!(i32, "int", "(2147483647)", "(-2147483647 - 1)");
impl_integer_acc!(i64, "long long", "(9223372036854775807LL)", "(-9223372036854775807LL - 1LL)");
impl_integer_acc!(u8, "unsigned char", "(255ULL)", "(@TACC@)0");
impl_integer_acc!(u16, "unsigned short", "(65535ULL)", "(@TACC@)0");
impl_integer_acc!(u32, "unsigned int", "(4294967295ULL)", "(@TACC@)0");
impl_integer_acc!(u64, "unsigned long long", "(18446744073709551615ULL)", "(@TACC@)0");

impl ReduceAcc for isize {
    const SPEC: AccSpec = <i64 as ReduceAcc>::SPEC;
}

impl ReduceAcc for usize {
    const SPEC: AccSpec = <u64 as ReduceAcc>::SPEC;
}

/// Promotion-safe unsigned type for modular integer sum/product.
pub(super) fn unsigned_arith_cname(cname: &str) -> &'static str {
    match cname {
        "signed char" | "short" | "int" | "unsigned char" | "unsigned short" | "unsigned int" => "unsigned int",
        "long long" | "unsigned long long" => "unsigned long long",
        _ => panic!("not a supported integer accumulator: {cname}"),
    }
}

/// Identities of a scalar accumulator, cast from `int`.
const SCALAR_ZERO: &str = "(@TACC@)0";
const SCALAR_ONE: &str = "(@TACC@)1";
/// Identities of a complex accumulator: a struct has no cast from `int`, so it is constructed.
const COMPLEX_ZERO: &str = "@TACC@(0.0, 0.0)";
const COMPLEX_ONE: &str = "@TACC@(1.0, 0.0)";

/// The reduction to perform. One variant per row of the table in the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    Sum,
    Prod,
    Mean,
    L2Norm,
    Min,
    Max,
    All,
    Any,
    CountNonZero,
}

impl UnaryOp {
    /// Kernel symbol suffix and cache-key component.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Prod => "prod",
            Self::Mean => "mean",
            Self::L2Norm => "l2_norm",
            Self::Min => "min",
            Self::Max => "max",
            Self::All => "all",
            Self::Any => "any",
            Self::CountNonZero => "count_nonzero",
        }
    }

    fn casts_element(self) -> bool {
        matches!(self, Self::Sum | Self::Prod | Self::Mean)
    }

    /// Source text for the accumulator's initial value. Must be the operation's identity — see the
    /// module docs.
    ///
    /// Every field is read from the accumulator spec: the identities and the infinities are
    /// type-dependent, and a struct accumulator is the reason they cannot be a `format!` here.
    /// `n_contract` is not needed here, only in [`Self::post`].
    fn init(self, acc: &AccSpec) -> String {
        match self {
            Self::Sum | Self::Mean | Self::L2Norm | Self::Any | Self::CountNonZero => acc.zero.to_string(),
            Self::Prod | Self::All => acc.one.to_string(),
            Self::Min => acc.min_init.to_string(),
            Self::Max => acc.max_init.to_string(),
        }
    }

    /// `acc = FOLD(acc, x)`, with `A` the accumulator and `X` the element, typed `@TIN@`.
    fn fold(self, tin: &str, acc: &AccSpec) -> String {
        if is_int_cname(acc.cname) && matches!(self, Self::Sum | Self::Prod | Self::Min | Self::Max) {
            let arith = unsigned_arith_cname(acc.cname);
            return match self {
                Self::Sum => format!("(({arith})(A) + ({arith})(X))"),
                Self::Prod => format!("(({arith})(A) * ({arith})(X))"),
                Self::Min => "((A) < (@TACC@)(X) ? (A) : (@TACC@)(X))".to_string(),
                Self::Max => "((A) > (@TACC@)(X) ? (A) : (@TACC@)(X))".to_string(),
                _ => unreachable!("integer arithmetic fold is only used by sum/prod/min/max"),
            };
        }
        match self {
            Self::Sum | Self::Mean => "((A) + (X))",
            Self::Prod => "((A) * (X))",
            Self::Min => "RSTSR_MIN((A), (@TACC@)(X))",
            Self::Max => "RSTSR_MAX((A), (@TACC@)(X))",
            Self::L2Norm => "((A) + (@TACC@)rstsr_abs2(X))",
            // `(int)(X)` on a `bool` is 0/1, so `&` and `|` are the folds and the tree stays
            // integer.
            Self::All => "((A) & (@TACC@)(X))",
            Self::Any => "((A) | (@TACC@)(X))",
            // The cast wraps the *predicate*, not the element: there is no widening to do here.
            Self::CountNonZero => return format!("((A) + (@TACC@)({}))", super::exprs::nonzero(tin, "X")),
        }
        .to_string()
    }

    /// `COMB(a, b)` over two accumulators. Must be the same operation `fold` applies, and must be
    /// associative for the tree to be a valid reordering.
    fn comb(self, acc: &AccSpec) -> String {
        if is_int_cname(acc.cname) && matches!(self, Self::Sum | Self::Prod | Self::Min | Self::Max) {
            let arith = unsigned_arith_cname(acc.cname);
            return match self {
                Self::Sum => format!("(({arith})(A) + ({arith})(B))"),
                Self::Prod => format!("(({arith})(A) * ({arith})(B))"),
                Self::Min => "((A) < (B) ? (A) : (B))".to_string(),
                Self::Max => "((A) > (B) ? (A) : (B))".to_string(),
                _ => unreachable!("integer arithmetic combine is only used by sum/prod/min/max"),
            };
        }
        match self {
            Self::Sum | Self::Mean | Self::L2Norm => "((A) + (B))",
            Self::Prod => "((A) * (B))",
            Self::Min => "RSTSR_MIN((A), (B))",
            Self::Max => "RSTSR_MAX((A), (B))",
            Self::All => "((A) & (B))",
            Self::Any => "((A) | (B))",
            Self::CountNonZero => "((A) + (B))",
        }
        .to_string()
    }

    /// `@TOUT@` value produced from the finished accumulator. Applied once, at the writer, never
    /// inside the tree — otherwise `mean` would divide on every level.
    fn post(self) -> &'static str {
        match self {
            Self::Sum | Self::Prod | Self::Min | Self::Max => "(V)",
            // `n_contract` is the contracted size, which is the divisor the CPU uses
            // (`layout_axes.size()`); `rstsr_cdiv_count` divides in the accumulator's own type, so
            // a scalar and a complex pair share one spelling.
            Self::Mean => "rstsr_cdiv_count((V), n_contract)",
            Self::L2Norm => "sqrt(V)",
            // The tree ran in `int`; the output dtype is `bool`.
            Self::All | Self::Any => "((V) != 0)",
            Self::CountNonZero => "(V)",
        }
    }

    /// What a cross-block partial stores. The identity is a no-op for every row except the
    /// predicates, whose accumulator is `int` while the partial buffer is the output `bool`.
    fn partial(self) -> &'static str {
        match self {
            Self::All | Self::Any => "((V) != 0)",
            _ => "(V)",
        }
    }

    /// Extra `#define`s the fold text depends on.
    fn preamble(self, acc: &AccSpec) -> &'static str {
        match self {
            Self::Min | Self::Max => {
                if is_int_cname(acc.cname) {
                    ""
                } else {
                    // Inline helpers, not macros: the NaN/propagation tests must not re-evaluate an
                    // argument that is a global load (the macro form tripled the loads).
                    "\
__device__ __forceinline__ @TACC@ rstsr_min_impl(@TACC@ x, @TACC@ y) {
    return (x != x) ? x : ((y != y) ? y : fmin(x, y));
}
__device__ __forceinline__ @TACC@ rstsr_max_impl(@TACC@ x, @TACC@ y) {
    return (x != x) ? x : ((y != y) ? y : fmax(x, y));
}
#define RSTSR_MIN(x, y) rstsr_min_impl((x), (y))
#define RSTSR_MAX(x, y) rstsr_max_impl((x), (y))
"
                }
            },
            _ => "",
        }
    }
}

/// `@NAME@` is the kernel symbol, so each op shows up separately in a profiler.
///
/// `RSTSR_PREAMBLE` is placed before the macros because `RSTSR_MIN`/`RSTSR_MAX` are used *inside*
/// the `RSTSR_FOLD`/`RSTSR_COMB` replacement text, and macros must be defined before they expand.
const REDUCE_UNARY_ENTRY: &str = r#"
@KEEP_MAP@
@PREAMBLE@
#define RSTSR_SHFL_SCALAR(M, V, O) __shfl_down_sync((M), (V), (O))
#define RSTSR_SHFL_COMPLEX(M, V, O) rstsr_cshfl_down((M), (V), (O))
#define RSTSR_SHFL(M, V, O) (@SHFL@(M, V, O))
#define RSTSR_INIT        (@INIT@)
#define RSTSR_ELEMENT(X)  (@ELEMENT@)
#define RSTSR_FOLD(A, X)  (@FOLD@)
#define RSTSR_COMB(A, B)  (@COMB@)
#define RSTSR_POST(V)     (@POST@)
#define RSTSR_PARTIAL(V)  (@PARTIAL@)

#define RSTSR_STORE(V) do { \
    if (j < n_out) { \
        if (split == 1) c[j] = (@TOUT@)RSTSR_POST(V); \
        else partial[cta * n_out + j] = (@TOUT@)RSTSR_PARTIAL(V); \
    } \
} while (0)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TOUT@* __restrict__ partial,
    const @TIN@* __restrict__ a,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz con_run,      // inner contracted run length
    rstsr_isz step,         // element step per contracted index
    rstsr_keep_map con_outer, // outer contracted map; empty when con_run == n_contract
    rstsr_keep_map keep,    // K-order output map: shape, input stride, fastest axis first
    rstsr_usz split,        // contracted slices across blockIdx.y
    rstsr_usz chunk)        // contracted elements per slice (last slice is shorter)
{
    const rstsr_usz lane = (rstsr_usz)threadIdx.x & (@LANES@ - 1u);
    const rstsr_usz j = (rstsr_usz)blockIdx.x * @OPB@ + ((rstsr_usz)threadIdx.x >> @LOG2_LANES@);
    const rstsr_usz cta = (rstsr_usz)blockIdx.y;

    const rstsr_isz base = rstsr_keep_base(j, keep, @LANES@);

    const rstsr_usz start = cta * chunk;
    const rstsr_usz end = (start + chunk < n_contract) ? (start + chunk) : n_contract;

    // Four independent chains where the slice is long enough to hide load latency; one chain when
    // it is not, because the unrolled tail costs more than it saves at one element per lane.
#if @UNROLL@ == 4
    @TACC@ a0 = RSTSR_INIT;
    @TACC@ a1 = RSTSR_INIT;
    @TACC@ a2 = RSTSR_INIT;
    @TACC@ a3 = RSTSR_INIT;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        if (con_run == n_contract) {
            const rstsr_usz stride = @LANES@;
            rstsr_usz m = start + lane;
            for (; m + 3u * stride < end; m += 4u * stride) {
                a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(ap[(rstsr_isz)m * step]));
                a1 = RSTSR_FOLD(a1, RSTSR_ELEMENT(ap[(rstsr_isz)(m + stride) * step]));
                a2 = RSTSR_FOLD(a2, RSTSR_ELEMENT(ap[(rstsr_isz)(m + 2u * stride) * step]));
                a3 = RSTSR_FOLD(a3, RSTSR_ELEMENT(ap[(rstsr_isz)(m + 3u * stride) * step]));
            }
            if (m < end) { a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(ap[(rstsr_isz)m * step])); m += stride; }
            if (m < end) { a1 = RSTSR_FOLD(a1, RSTSR_ELEMENT(ap[(rstsr_isz)m * step])); m += stride; }
            if (m < end) { a2 = RSTSR_FOLD(a2, RSTSR_ELEMENT(ap[(rstsr_isz)m * step])); }
        } else if (con_run >= @LANES@) {
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oo = rstsr_keep_offset(outer, con_outer);
                for (;;) {
                    // Four chains while all four stay inside one contiguous run; a segment edge (or
                    // the chunk tail) falls back to one element so the offset update stays cheap.
                    if (m + 3u * @LANES@ < end && inner + 3u * @LANES@ < con_run) {
                        a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(ap[(rstsr_isz)inner * step + oo]));
                        a1 = RSTSR_FOLD(a1, RSTSR_ELEMENT(ap[(rstsr_isz)(inner + @LANES@) * step + oo]));
                        a2 = RSTSR_FOLD(a2, RSTSR_ELEMENT(ap[(rstsr_isz)(inner + 2u * @LANES@) * step + oo]));
                        a3 = RSTSR_FOLD(a3, RSTSR_ELEMENT(ap[(rstsr_isz)(inner + 3u * @LANES@) * step + oo]));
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
                    a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(ap[(rstsr_isz)inner * step + oo]));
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
                a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(ap[off]));
            }
        }
    }
    @TACC@ acc = RSTSR_COMB(RSTSR_COMB(a0, a1), RSTSR_COMB(a2, a3));
#else
    @TACC@ acc = RSTSR_INIT;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        if (con_run == n_contract) {
            for (rstsr_usz m = start + lane; m < end; m += @LANES@) {
                acc = RSTSR_FOLD(acc, RSTSR_ELEMENT(ap[(rstsr_isz)m * step]));
            }
        } else if (con_run >= @LANES@) {
            rstsr_usz m = start + lane;
            if (m < end) {
                rstsr_usz outer = m / con_run;
                rstsr_usz inner = m - outer * con_run;
                rstsr_isz oo = rstsr_keep_offset(outer, con_outer);
                for (;;) {
                    acc = RSTSR_FOLD(acc, RSTSR_ELEMENT(ap[(rstsr_isz)inner * step + oo]));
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
                acc = RSTSR_FOLD(acc, RSTSR_ELEMENT(ap[off]));
            }
        }
    }
#endif

    // Stage 1: within a warp. `__syncwarp()` forces reconvergence after the divergent guard, which
    // is what makes `__activemask()` meaningful here.
    __syncwarp();
    const int ws = warpSize;
    for (int off = (@LANES@ <= 32 ? (@LANES@ >> 1) : (ws >> 1)); off > 0; off >>= 1) {
        @TACC@ other = RSTSR_SHFL(__activemask(), acc, off);
        acc = (((rstsr_usz)off + lane < @LANES@) ? RSTSR_COMB(acc, other) : acc);
    }

    // Stage 2: only when one output spans several warps. Statically dead for LANES <= 32.
    const int nw = @LANES@ / ws;
    if (@LANES@ > 32 && nw > 1) {
        __shared__ @TACC@ wpart[@MAXW@];
        const int tl = (int)((unsigned)threadIdx.x & (unsigned)(ws - 1));
        const int wid = (int)((unsigned)threadIdx.x / (unsigned)ws);
        if (tl == 0) wpart[wid] = acc;
        __syncthreads();

        if (wid % nw == 0) {
            @TACC@ v = (tl < nw) ? wpart[(wid / nw) * nw + tl] : RSTSR_INIT;
            for (int off = nw >> 1; off > 0; off >>= 1) {
                @TACC@ o = RSTSR_SHFL(__activemask(), v, off);
                v = (((int)tl + off < nw) ? RSTSR_COMB(v, o) : v);
            }
            if (tl == 0) { RSTSR_STORE(v); }
        }
        return;
    }

    if (lane == 0) { RSTSR_STORE(acc); }
}
"#;

/// Which vectorized fast path a reduction launch uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VecMode {
    Scalar,
    /// Four contiguous contracted elements per thread along a unit-step run.
    Input,
    /// Four adjacent outputs per thread along a unit-stride keep axis.
    Output,
}

/// 16-byte load/store helpers for the vectorized paths. `float4`/`double2` are available to the
/// HIPRTC/NVRTC source by default (the byte-copy kernel already relies on `double2`).
pub(crate) fn vload_helpers(tin: &str, store: bool) -> String {
    let mut s = String::new();
    match tin {
        "float" => {
            s.push_str(
                r#"
struct alignas(16) rstsr_v4 { float v[4]; };
__device__ __forceinline__ rstsr_v4 rstsr_load4(const float* p) {
    rstsr_v4 r;
    *reinterpret_cast<float4*>(r.v) = *reinterpret_cast<const float4*>(p);
    return r;
}
"#,
            );
            if store {
                s.push_str(
                    r#"
__device__ __forceinline__ void rstsr_store4(float* p, const float* v) {
    float4 r;
    r.x = v[0]; r.y = v[1]; r.z = v[2]; r.w = v[3];
    *reinterpret_cast<float4*>(p) = r;
}
"#,
                );
            }
        },
        "double" => {
            s.push_str(
                r#"
struct alignas(16) rstsr_v4 { double v[4]; };
__device__ __forceinline__ rstsr_v4 rstsr_load4(const double* p) {
    rstsr_v4 r;
    double2 a = *reinterpret_cast<const double2*>(p);
    double2 b = *reinterpret_cast<const double2*>(p + 2);
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = b.x; r.v[3] = b.y;
    return r;
}
"#,
            );
            if store {
                s.push_str(
                    r#"
__device__ __forceinline__ void rstsr_store4(double* p, const double* v) {
    double2 a; a.x = v[0]; a.y = v[1];
    double2 b; b.x = v[2]; b.y = v[3];
    *reinterpret_cast<double2*>(p) = a;
    *reinterpret_cast<double2*>(p + 2) = b;
}
"#,
                );
            }
        },
        _ => unreachable!("vector helpers are only generated for float/double"),
    }
    s
}

/// Input-vectorized unary reduction: lanes cooperate on one output along a contiguous contracted
/// run; each thread's 16-byte load covers four elements, folded into four chains.
const REDUCE_UNARY_VEC_IN_ENTRY: &str = r#"
@KEEP_MAP@
@PREAMBLE@
@VLOAD_HELPERS@
#define RSTSR_SHFL_SCALAR(M, V, O) __shfl_down_sync((M), (V), (O))
#define RSTSR_SHFL_COMPLEX(M, V, O) rstsr_cshfl_down((M), (V), (O))
#define RSTSR_SHFL(M, V, O) (@SHFL@(M, V, O))
#define RSTSR_INIT        (@INIT@)
#define RSTSR_ELEMENT(X)  (@ELEMENT@)
#define RSTSR_FOLD(A, X)  (@FOLD@)
#define RSTSR_COMB(A, B)  (@COMB@)
#define RSTSR_POST(V)     (@POST@)
#define RSTSR_PARTIAL(V)  (@PARTIAL@)

#define RSTSR_STORE(V) do { \
    if (j < n_out) { \
        if (split == 1) c[j] = (@TOUT@)RSTSR_POST(V); \
        else partial[cta * n_out + j] = (@TOUT@)RSTSR_PARTIAL(V); \
    } \
} while (0)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TOUT@* __restrict__ partial,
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

    @TACC@ a0 = RSTSR_INIT;
    @TACC@ a1 = RSTSR_INIT;
    @TACC@ a2 = RSTSR_INIT;
    @TACC@ a3 = RSTSR_INIT;
    if (j < n_out && start < end) {
        const @TIN@* ap = a + base;
        rstsr_usz m = start;
        const rstsr_usz tile = (rstsr_usz)@LANES@ * 4u;
        for (; m + tile <= end; m += tile) {
            rstsr_v4 v = rstsr_load4(ap + m + lane * 4u);
            a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(v.v[0]));
            a1 = RSTSR_FOLD(a1, RSTSR_ELEMENT(v.v[1]));
            a2 = RSTSR_FOLD(a2, RSTSR_ELEMENT(v.v[2]));
            a3 = RSTSR_FOLD(a3, RSTSR_ELEMENT(v.v[3]));
        }
        for (rstsr_usz t = m + lane; t < end; t += @LANES@) {
            a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(ap[t]));
        }
    }
    @TACC@ acc = RSTSR_COMB(RSTSR_COMB(a0, a1), RSTSR_COMB(a2, a3));

    __syncwarp();
    const int ws = warpSize;
    for (int off = (@LANES@ <= 32 ? (@LANES@ >> 1) : (ws >> 1)); off > 0; off >>= 1) {
        @TACC@ other = RSTSR_SHFL(__activemask(), acc, off);
        acc = (((rstsr_usz)off + lane < @LANES@) ? RSTSR_COMB(acc, other) : acc);
    }

    const int nw = @LANES@ / ws;
    if (@LANES@ > 32 && nw > 1) {
        __shared__ @TACC@ wpart[@MAXW@];
        const int tl = (int)((unsigned)threadIdx.x & (unsigned)(ws - 1));
        const int wid = (int)((unsigned)threadIdx.x / (unsigned)ws);
        if (tl == 0) wpart[wid] = acc;
        __syncthreads();

        if (wid % nw == 0) {
            @TACC@ v = (tl < nw) ? wpart[(wid / nw) * nw + tl] : RSTSR_INIT;
            for (int off = nw >> 1; off > 0; off >>= 1) {
                @TACC@ o = RSTSR_SHFL(__activemask(), v, off);
                v = (((int)tl + off < nw) ? RSTSR_COMB(v, o) : v);
            }
            if (tl == 0) { RSTSR_STORE(v); }
        }
        return;
    }

    if (lane == 0) { RSTSR_STORE(acc); }
}
"#;

/// Output-vectorized unary reduction: each thread owns four adjacent outputs (fastest keep axis
/// unit stride) and reads one 16-byte vector per contracted element. Only the single-run fast path
/// is handled; the scalar kernel keeps the general map walk.
const REDUCE_UNARY_VEC_OUT_ENTRY: &str = r#"
@KEEP_MAP@
@PREAMBLE@
@VLOAD_HELPERS@
#define RSTSR_INIT        (@INIT@)
#define RSTSR_ELEMENT(X)  (@ELEMENT@)
#define RSTSR_FOLD(A, X)  (@FOLD@)
#define RSTSR_POST(V)     (@POST@)
#define RSTSR_PARTIAL(V)  (@PARTIAL@)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    @TOUT@* __restrict__ partial,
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
    if (start >= end) return;

    @TACC@ a0 = RSTSR_INIT;
    @TACC@ a1 = RSTSR_INIT;
    @TACC@ a2 = RSTSR_INIT;
    @TACC@ a3 = RSTSR_INIT;
    const @TIN@* ap = a + base;
    for (rstsr_usz m = start; m < end; ++m) {
        rstsr_v4 v = rstsr_load4(ap + (rstsr_isz)m * step);
        a0 = RSTSR_FOLD(a0, RSTSR_ELEMENT(v.v[0]));
        a1 = RSTSR_FOLD(a1, RSTSR_ELEMENT(v.v[1]));
        a2 = RSTSR_FOLD(a2, RSTSR_ELEMENT(v.v[2]));
        a3 = RSTSR_FOLD(a3, RSTSR_ELEMENT(v.v[3]));
    }
    @TOUT@ o[4];
    o[0] = (@TOUT@)RSTSR_POST(a0);
    o[1] = (@TOUT@)RSTSR_POST(a1);
    o[2] = (@TOUT@)RSTSR_POST(a2);
    o[3] = (@TOUT@)RSTSR_POST(a3);
    if (split == 1) {
        rstsr_store4(c + j0, o);
    } else {
        @TOUT@ p[4];
        p[0] = (@TOUT@)RSTSR_PARTIAL(a0);
        p[1] = (@TOUT@)RSTSR_PARTIAL(a1);
        p[2] = (@TOUT@)RSTSR_PARTIAL(a2);
        p[3] = (@TOUT@)RSTSR_PARTIAL(a3);
        rstsr_store4(partial + cta * n_out + j0, p);
    }
}
"#;

/// Warp-per-output combine; [`combine_geometry`] decides when it is used.
const REDUCE_UNARY_COMBINE_WARP: &str = r#"
@PREAMBLE@
#define RSTSR_SHFL_SCALAR(M, V, O) __shfl_down_sync((M), (V), (O))
#define RSTSR_SHFL_COMPLEX(M, V, O) rstsr_cshfl_down((M), (V), (O))
#define RSTSR_SHFL(M, V, O) (@SHFL@(M, V, O))
#define RSTSR_INIT        (@INIT@)
#define RSTSR_COMB(A, B)  (@COMB@)
#define RSTSR_POST(V)     (@POST@)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    const @TOUT@* __restrict__ partial,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz split)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x;
    const int lane = (int)((unsigned)threadIdx.x & 31u);
    @TACC@ acc = (@TACC@)(@INIT@);
    for (rstsr_usz cta = (rstsr_usz)lane; cta < split; cta += 32u) {
        acc = RSTSR_COMB(acc, (@TACC@)partial[cta * n_out + j]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        @TACC@ o = RSTSR_SHFL(RSTSR_WARP_MASK, acc, off);
        acc = ((lane + off < 32) ? RSTSR_COMB(acc, o) : acc);
    }
    if (lane == 0) c[j] = (@TOUT@)RSTSR_POST(acc);
}
"#;

/// Combine the `split` partials of each output in CTA order: a fixed, deterministic sum order.
const REDUCE_UNARY_COMBINE: &str = r#"
@PREAMBLE@
#define RSTSR_COMB(A, B)  (@COMB@)
#define RSTSR_POST(V)     (@POST@)

extern "C" __global__ void @NAME@(
    @TOUT@* __restrict__ c,
    const @TOUT@* __restrict__ partial,
    rstsr_usz n_out,
    rstsr_usz n_contract,
    rstsr_usz split)
{
    const rstsr_usz j = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
    if (j >= n_out) return;
    @TOUT@ acc = partial[j];
    for (rstsr_usz cta = 1; cta < split; ++cta) {
        acc = (@TOUT@)RSTSR_COMB(acc, partial[cta * n_out + j]);
    }
    c[j] = (@TOUT@)RSTSR_POST(acc);
}
"#;

/// Token substitution, in the caller's order. Shared with [`super::reduce_arg`]: the ordering rule
/// (producers before consumers) is the caller's problem, but the mechanics are not worth a copy.
pub(super) fn render(template: &str, subs: &[(&str, &str)]) -> String {
    let mut s = template.to_string();
    for (name, text) in subs {
        s = s.replace(name, text);
    }
    s
}

fn render_entry(
    op: UnaryOp,
    acc: &AccSpec,
    name: &str,
    tin: &str,
    tout: &str,
    lanes: u32,
    block: u32,
    unroll: usize,
    map_w: usize,
    element: &str,
) -> String {
    let keep_map = keep_map_struct(map_w);
    let init = op.init(acc);
    let opb = (block / lanes).to_string();
    let lanes_s = lanes.to_string();
    let log2_s = lanes.trailing_zeros().to_string();
    let maxw_s = MAX_WARPS_PER_BLOCK.to_string();
    let unroll_s = unroll.to_string();
    render(REDUCE_UNARY_ENTRY, &[
        // Producers before consumers: fold/combine/post contain `@TACC@` references.
        ("@KEEP_MAP@", &keep_map),
        ("@PREAMBLE@", op.preamble(acc)),
        ("@NAME@", name),
        ("@ELEMENT@", element),
        ("@FOLD@", &op.fold(tin, acc)),
        ("@COMB@", &op.comb(acc)),
        ("@POST@", op.post()),
        ("@PARTIAL@", op.partial()),
        ("@INIT@", init.as_str()),
        ("@SHFL@", acc.shfl),
        ("@TIN@", tin),
        ("@TACC@", acc.cname),
        ("@TOUT@", tout),
        ("@LANES@", lanes_s.as_str()),
        ("@LOG2_LANES@", log2_s.as_str()),
        ("@OPB@", opb.as_str()),
        ("@MAXW@", maxw_s.as_str()),
        ("@UNROLL@", unroll_s.as_str()),
    ])
}

/// Whether the layout qualifies for a vectorized fast path. The planner's geometry is unchanged;
/// only the launch template and (for output vectors) the block count adapt.
pub(crate) fn unary_vec_mode(plan: &ReducePlanK, offset_a: usize, offset_c: usize, tin: &str, tout: &str) -> VecMode {
    if tin != tout || (tin != "float" && tin != "double") {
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
    // Input vectors: unit-step run, block chunk aligned to the vector width, every keep stride a
    // multiple of four so every output's base stays 16-byte aligned.
    if plan.con_step == 1 && plan.chunk % 4 == 0 && (0..ndim).all(|i| keep.stride[i] % 4 == 0) {
        return VecMode::Input;
    }
    // Output vectors: one output per thread, four adjacent outputs share a 16-byte load along a
    // unit-stride keep axis. Only a stride-0 contraction wins for value reductions (the broadcast
    // case); streaming contractions are already at the memory roof with scalar loads.
    if plan.lanes == 1
        && plan.n_out >= 2048
        && ndim >= 1
        && keep.shape[0] % 4 == 0
        && keep.stride[0] == 1
        && (1..ndim).all(|i| keep.stride[i] % 4 == 0)
        && plan.con_step == 0
    {
        return VecMode::Output;
    }
    VecMode::Scalar
}

fn render_vec_in(
    op: UnaryOp,
    acc: &AccSpec,
    name: &str,
    tin: &str,
    tout: &str,
    lanes: u32,
    block: u32,
    map_w: usize,
    element: &str,
) -> String {
    let keep_map = keep_map_struct(map_w);
    let init = op.init(acc);
    let opb = (block / lanes).to_string();
    let lanes_s = lanes.to_string();
    let log2_s = lanes.trailing_zeros().to_string();
    let maxw_s = MAX_WARPS_PER_BLOCK.to_string();
    let helpers = vload_helpers(tin, false);
    render(REDUCE_UNARY_VEC_IN_ENTRY, &[
        ("@KEEP_MAP@", &keep_map),
        ("@PREAMBLE@", op.preamble(acc)),
        ("@VLOAD_HELPERS@", &helpers),
        ("@NAME@", name),
        ("@ELEMENT@", element),
        ("@FOLD@", &op.fold(tin, acc)),
        ("@COMB@", &op.comb(acc)),
        ("@POST@", op.post()),
        ("@PARTIAL@", op.partial()),
        ("@INIT@", init.as_str()),
        ("@SHFL@", acc.shfl),
        ("@TIN@", tin),
        ("@TACC@", acc.cname),
        ("@TOUT@", tout),
        ("@LANES@", lanes_s.as_str()),
        ("@LOG2_LANES@", log2_s.as_str()),
        ("@OPB@", opb.as_str()),
        ("@MAXW@", maxw_s.as_str()),
    ])
}

fn render_vec_out(
    op: UnaryOp,
    acc: &AccSpec,
    name: &str,
    tin: &str,
    tout: &str,
    block: u32,
    map_w: usize,
    element: &str,
) -> String {
    let keep_map = keep_map_struct(map_w);
    let init = op.init(acc);
    let opb = block.to_string();
    let helpers = vload_helpers(tin, true);
    render(REDUCE_UNARY_VEC_OUT_ENTRY, &[
        ("@KEEP_MAP@", &keep_map),
        ("@PREAMBLE@", op.preamble(acc)),
        ("@VLOAD_HELPERS@", &helpers),
        ("@NAME@", name),
        ("@ELEMENT@", element),
        ("@FOLD@", &op.fold(tin, acc)),
        ("@POST@", op.post()),
        ("@PARTIAL@", op.partial()),
        ("@INIT@", init.as_str()),
        ("@TIN@", tin),
        ("@TACC@", acc.cname),
        ("@TOUT@", tout),
        ("@OPB@", opb.as_str()),
    ])
}

fn element_cast(op: UnaryOp, tin: &str, acc: &AccSpec) -> Result<String> {
    if op.casts_element() {
        cast_expr_c(tin, acc.cname, "X")
    } else {
        Ok("(X)".to_string())
    }
}

fn render_combine(op: UnaryOp, acc: &AccSpec, name: &str, tout: &str, warp: bool) -> String {
    let init = op.init(acc);
    let template = if warp { REDUCE_UNARY_COMBINE_WARP } else { REDUCE_UNARY_COMBINE };
    render(template, &[
        ("@PREAMBLE@", op.preamble(acc)),
        ("@NAME@", name),
        ("@COMB@", &op.comb(acc)),
        ("@POST@", op.post()),
        ("@INIT@", init.as_str()),
        ("@SHFL@", acc.shfl),
        ("@TACC@", acc.cname),
        ("@TOUT@", tout),
    ])
}

fn assemble(includes: &[&str], body: &str) -> String {
    let mut s = String::from(crate::kernel::CUDA_PRELUDE);
    s.push_str(crate::kernel::WARP_MASK_DEF);
    s.push_str(&super::splice_includes(includes));
    let _ = write!(s, "\n{body}");
    s
}

/// Compile-or-fetch the entry. The discriminator carries the op, the three type names and the
/// geometry, because all of them are baked into the source.
///
/// Shared with [`super::reduce_pair`]: the cache, the key derivation and the include splice have
/// nothing to do with how many accumulators the body uses.
pub(super) fn reduce_unary_function(
    device: &DeviceCuda,
    name: &str,
    disc: &str,
    includes: &[&str],
    entries: impl FnOnce() -> String,
) -> Result<Arc<CudaFunction>> {
    let cache = device.ordinal_obj().planned_cache();
    if let Some(f) = cache.entries.lock().unwrap_or_else(|e| e.into_inner()).get(disc) {
        return Ok(f.clone());
    }
    let src = assemble(includes, &entries());
    let key = crate::kernel::make_key(device.ordinal_obj(), name, &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    cache.entries.lock().unwrap_or_else(|e| e.into_inner()).insert(disc.to_string(), f.clone());
    Ok(f)
}

/// Second stage of a split reduction: a warp per output when the output is short and the split
/// long, else one thread per output. Returns `(blocks, threads, warp_per_output)`.
pub(super) fn combine_geometry(op: &str, n_out: usize, split: u32) -> Result<(usize, u32, bool)> {
    if n_out <= 8 && split > 32 {
        return Ok((n_out, 32, true));
    }
    let blocks = n_out.div_ceil(BLOCK);
    rstsr_assert!(blocks <= u32::MAX as usize, UnImplemented, "{backend} {op}: combine grid exceeds u32")?;
    Ok((blocks, BLOCK as u32, false))
}

/// Launch a unary reduction for a plan produced by [`super::reduce_plan::classify_reduce_k`].
///
/// `c` is the caller's output buffer, already sized to `plan.n_out`; `a` is the operand and `las`
/// its contracted part (only for the base offset — all addressing comes from `plan`).
///
/// The three roles from the module docs appear here as two type parameters (`TIn` loaded, `TOut`
/// stored) and one value (`acc`, the accumulator's C name and infinities). The accumulator is a
/// value rather than a third type parameter because nothing in the argument list would constrain
/// it, so every caller would need an explicit turbofish to avoid `E0283`.
pub(crate) fn reduce_unary_launch<TIn, TOut>(
    device: &DeviceCuda,
    op: UnaryOp,
    acc: AccSpec,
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

    let vec_mode = unary_vec_mode(plan, las.offset(), lc.offset(), TIn::CNAME, TOut::CNAME);
    let vec_code = match vec_mode {
        VecMode::Scalar => "0",
        VecMode::Input => "I",
        VecMode::Output => "O",
    };
    let grid_blocks = match vec_mode {
        VecMode::Output => plan.grid_blocks().div_ceil(4),
        _ => plan.grid_blocks(),
    };
    let (split, chunk) = if vec_mode == VecMode::Output && split > 1 {
        let s = split * 2;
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

    let element = element_cast(op, TIn::CNAME, &acc)?;

    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;

    let name = format!("rstsr_reduce_{}", op.name());
    let unroll = if chunk >= 4 * lanes as usize { 4 } else { 1 };
    let map_w = map_width(&[&con_outer, &keep]);
    let disc =
        format!("{name}|{}|{}|{}|L{lanes}|B{block}|U{unroll}|W{map_w}|V{vec_code}", TIn::CNAME, acc.cname, TOut::CNAME);
    // A mixed-dtype instantiation may need both types' includes; the same-dtype case is a no-op.
    let mut includes: Vec<&'static str> = TIn::INCLUDES.to_vec();
    for inc in TOut::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }

    let f = reduce_unary_function(device, &name, &disc, &includes, || match vec_mode {
        VecMode::Scalar => {
            render_entry(op, &acc, &name, TIn::CNAME, TOut::CNAME, lanes, block, unroll, map_w, &element)
        },
        VecMode::Input => render_vec_in(op, &acc, &name, TIn::CNAME, TOut::CNAME, lanes, block, map_w, &element),
        VecMode::Output => render_vec_out(op, &acc, &name, TIn::CNAME, TOut::CNAME, block, map_w, &element),
    })?;

    // SAFETY: `MaybeUninit<TOut>` and `TOut` are layout-identical; the kernel writes every visited
    // element (exactly once per `j < n_out`) and `c` holds `n_out`.
    let c_typed: &mut CudaBuffer<TOut> =
        unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<TOut>> as *mut CudaBuffer<TOut>) };

    let partial = if split > 1 {
        let len = split as usize * n_out;
        Some(CudaBuffer::<TOut>::new_f(exec, len)?)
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
            "{name2}|{}|{}|{}|B{block}|{}|V{vec_code}",
            TIn::CNAME,
            acc.cname,
            TOut::CNAME,
            if warp_combine { "W" } else { "T" }
        );
        let f2 = reduce_unary_function(device, &name2, &disc2, &includes, || {
            render_combine(op, &acc, &name2, TOut::CNAME, warp_combine)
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
    use super::super::reduce_plan::{classify_reduce_k, DeviceTuning, MAX_LANES};
    use super::*;

    /// A scalar accumulator for the checks that must hold for every row.
    const SCALAR_ACC: AccSpec = <f64 as ReduceAcc>::SPEC;
    /// A struct accumulator, for the rows whose text is allowed to differ with it.
    const COMPLEX_ACC: AccSpec = <Complex<f64> as ReduceAcc>::SPEC;
    const INTEGER_ACCS: [AccSpec; 10] = [
        <i8 as ReduceAcc>::SPEC,
        <i16 as ReduceAcc>::SPEC,
        <i32 as ReduceAcc>::SPEC,
        <i64 as ReduceAcc>::SPEC,
        <isize as ReduceAcc>::SPEC,
        <u8 as ReduceAcc>::SPEC,
        <u16 as ReduceAcc>::SPEC,
        <u32 as ReduceAcc>::SPEC,
        <u64 as ReduceAcc>::SPEC,
        <usize as ReduceAcc>::SPEC,
    ];

    /// Every row of the table, so a new op cannot be added without the checks below seeing it.
    const ALL_OPS: [UnaryOp; 9] = [
        UnaryOp::Sum,
        UnaryOp::Prod,
        UnaryOp::Mean,
        UnaryOp::L2Norm,
        UnaryOp::Min,
        UnaryOp::Max,
        UnaryOp::All,
        UnaryOp::Any,
        UnaryOp::CountNonZero,
    ];

    fn layout(shape: &[usize], stride: &[isize], offset: usize) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), stride.to_vec(), offset).unwrap()
    }

    /// Every row of the table must be internally consistent, because a mistake here shows up as an
    /// NVRTC error at runtime — on a rented GPU, not in `cargo test`.
    #[test]
    fn op_table_is_well_formed() {
        for op in ALL_OPS {
            let init = op.init(&SCALAR_ACC);
            assert!(!init.is_empty(), "{:?}: empty init", op);
            // `fold` and `comb` must consume both macro parameters, or the C macro fails to expand.
            assert!(op.fold("double", &SCALAR_ACC).contains("(A)"), "{:?}: fold must use the accumulator", op);
            assert!(op.fold("double", &SCALAR_ACC).contains("(X)"), "{:?}: fold must use the element", op);
            assert!(op.comb(&SCALAR_ACC).contains("(A)") && op.comb(&SCALAR_ACC).contains("(B)"), "{:?}: comb", op);
            assert!(op.post().contains("(V)"), "{:?}: post must use the accumulator", op);
            assert!(!op.name().contains('@'), "{:?}: unresolved token in the name", op);
        }

        // Arithmetic rows receive an already-cast element; extrema keep their direct element cast.
        for op in [UnaryOp::Sum, UnaryOp::Prod, UnaryOp::Mean] {
            assert!(!op.fold("double", &SCALAR_ACC).contains("(@TACC@)(X)"), "{op:?}");
        }
        for op in [UnaryOp::Min, UnaryOp::Max] {
            assert!(op.fold("double", &SCALAR_ACC).contains("(@TACC@)(X)"), "{op:?}");
        }
        // `l2_norm` folds the squared magnitude instead, which keeps the element in its own type
        // for a complex operand and lands in the real accumulator.
        assert!(UnaryOp::L2Norm.fold("rstsr_c64", &SCALAR_ACC).contains("rstsr_abs2(X)"));
    }

    /// Every token that appears in the template or in a table row must have a substitution, and the
    /// rows that expand *into* other tokens must be substituted first. Both checks are cheap here
    /// and expensive on a rented GPU: an unsubstituted token reaches NVRTC and fails at launch
    /// time, not at `cargo test` time.
    #[test]
    fn every_token_is_substituted_in_the_right_order() {
        fn tokens(text: &str) -> Vec<&str> {
            let bytes = text.as_bytes();
            let mut out = vec![];
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'@' {
                    if let Some(j) = text[i + 1..].find('@') {
                        out.push(&text[i..i + j + 2]);
                        i += j + 2;
                        continue;
                    }
                }
                i += 1;
            }
            out
        }

        // The substitution list, in the order the launcher applies it. Kept in one place so the
        // ordering assertion below is about the real order, not a copy of it.
        let order = [
            "@KEEP_MAP@",
            "@PREAMBLE@",
            "@NAME@",
            "@ELEMENT@",
            "@FOLD@",
            "@COMB@",
            "@POST@",
            "@PARTIAL@",
            "@INIT@",
            "@SHFL@",
            "@TIN@",
            "@TACC@",
            "@TOUT@",
            "@LANES@",
            "@LOG2_LANES@",
            "@OPB@",
            "@MAXW@",
            "@UNROLL@",
            "@VLOAD_HELPERS@",
        ];

        for op in ALL_OPS {
            for text in [
                op.fold("double", &SCALAR_ACC),
                op.comb(&SCALAR_ACC),
                op.post().to_string(),
                op.partial().to_string(),
                op.preamble(&SCALAR_ACC).to_string(),
            ] {
                for t in tokens(&text) {
                    assert!(order.contains(&t), "{op:?}: {t} has no substitution");
                }
            }
        }
        for t in tokens(REDUCE_UNARY_ENTRY) {
            assert!(order.contains(&t), "template uses {t}, which is not substituted");
        }
        for t in tokens(REDUCE_UNARY_VEC_IN_ENTRY) {
            assert!(order.contains(&t), "input-vector template uses {t}, which is not substituted");
        }
        for t in tokens(REDUCE_UNARY_VEC_OUT_ENTRY) {
            assert!(order.contains(&t), "output-vector template uses {t}, which is not substituted");
        }
        for t in tokens(REDUCE_UNARY_COMBINE) {
            assert!(
                matches!(t, "@PREAMBLE@" | "@NAME@" | "@COMB@" | "@POST@" | "@SHFL@" | "@TOUT@"),
                "combine template uses {t}, which is not substituted"
            );
        }

        // A token whose replacement text contains another token must come first.
        for producer in ["@ELEMENT@", "@FOLD@", "@COMB@", "@POST@"] {
            for consumer in ["@TIN@", "@TACC@", "@TOUT@"] {
                let (p, c) = (
                    order.iter().position(|t| *t == producer).unwrap(),
                    order.iter().position(|t| *t == consumer).unwrap(),
                );
                assert!(p < c, "{producer} must be substituted before {consumer}");
            }
        }
    }

    /// `Min`/`Max` are the only rows that need the type-dependent infinities, and both must
    /// actually use them — a `0` there would make every negative result wrong.
    #[test]
    fn extremes_start_from_the_infinities() {
        let sentinel = AccSpec { min_init: "MIN", max_init: "MAX", ..SCALAR_ACC };
        assert_eq!(UnaryOp::Min.init(&sentinel), "MIN");
        assert_eq!(UnaryOp::Max.init(&sentinel), "MAX");
        // The others ignore them entirely.
        for op in [UnaryOp::Sum, UnaryOp::Prod, UnaryOp::Mean, UnaryOp::L2Norm] {
            assert!(!op.init(&sentinel).contains("INF"), "{op:?}");
        }
        // Both spellings must be header-free builtins, or NVRTC fails to compile the kernel.
        for inf in [<f64 as ReduceAcc>::SPEC.min_init, <f32 as ReduceAcc>::SPEC.max_init] {
            assert!(inf.starts_with("(__"), "{inf}: expected a compiler builtin");
        }
    }

    /// The post-step is applied once, at the writer; `mean`'s divisor is the contracted size.
    #[test]
    fn mean_divides_once_by_the_contraction() {
        // One text for both accumulator kinds: the helper divides in the accumulator's own type.
        assert_eq!(UnaryOp::Mean.post(), "rstsr_cdiv_count((V), n_contract)");
        // The identity of `mean` is a sum, not a mean: the divisor is applied after the tree, and
        // the identity is the accumulator's own zero text (a token the render substitutes).
        assert_eq!(UnaryOp::Mean.init(&SCALAR_ACC), SCALAR_ACC.zero);
        assert_eq!(UnaryOp::Mean.init(&COMPLEX_ACC), COMPLEX_ACC.zero);
    }

    /// A unary reduction owns its output buffer, so the plan needs no second-operand strides.
    #[test]
    fn unary_plan_uses_the_k_order_map() {
        let (n_p, n_i) = (1000usize, 10240usize);
        let la = layout(&[n_p, n_i], &[n_i as isize, 1], 0);
        let (_, lm) = la.dim_split_axes(&[1]).unwrap();
        let lc = layout_for_array_copy(&lm, TensorIterOrder::K).unwrap();

        let plan = classify_reduce_k(&la, &lc, &[1], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!(plan.con_step, 1);
        assert_eq!((plan.keep.ndim, plan.keep.shape[0], plan.keep.stride[0]), (1, n_p as u64, n_i as i64));
        assert!(plan.lanes.is_power_of_two() && plan.lanes <= MAX_LANES);
        assert_eq!(plan.outputs_per_block * plan.lanes, plan.block);
    }

    /// Below the split gate a full reduction still fits one block; large ones split the run.
    #[test]
    fn full_reduction_splits_only_above_the_gate() {
        for (shape, want_lanes) in [(&[100usize, 1024][..], 256u32), (&[64][..], 64), (&[3, 4, 5][..], 64)] {
            let n: usize = shape.iter().product();
            let stride: Vec<isize> =
                (0..shape.len()).map(|k| shape[k + 1..].iter().product::<usize>() as isize).collect();
            let la = layout(shape, &stride, 0);
            let lc = layout(&[], &[], 0);
            let axes: Vec<isize> = (0..shape.len() as isize).collect();

            let plan = classify_reduce_k(&la, &lc, &axes, 8, DeviceTuning::test_device()).unwrap();
            assert_eq!(plan.n_contract, n);
            assert_eq!(plan.n_out, 1);
            assert_eq!(plan.grid_blocks(), 1);
            assert_eq!(plan.split, 1, "small full reductions must not pay a second launch");
            assert_eq!(plan.lanes, want_lanes);
        }

        let la = layout(&[4096, 4096], &[4096, 1], 0);
        let lc = layout(&[], &[], 0);
        let plan = classify_reduce_k(&la, &lc, &[0, 1], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!((plan.n_contract, plan.lanes, plan.split, plan.chunk), (16_777_216, 256, 128, 131072));
        assert_eq!(plan.grid_blocks(), 1);
    }

    /// `@COMB@`/`@POST@` text may use a macro only `preamble()` defines. The combine kernels are
    /// separate NVRTC modules, so each must carry the preamble first, or only the split path fails.
    #[test]
    fn combine_templates_carry_the_preamble() {
        assert!(UnaryOp::Max.comb(&SCALAR_ACC).contains("RSTSR_MAX"), "fixture: max combine needs the preamble");
        for t in [REDUCE_UNARY_COMBINE, REDUCE_UNARY_COMBINE_WARP] {
            assert!(t.trim_start().starts_with("@PREAMBLE@"), "combine template must define the preamble first");
        }
    }

    #[test]
    fn integer_specs_have_exact_identities_and_width_aliases() {
        let expected = [
            ("signed char", "(127)", "(-128)", "unsigned int"),
            ("short", "(32767)", "(-32768)", "unsigned int"),
            ("int", "(2147483647)", "(-2147483647 - 1)", "unsigned int"),
            ("long long", "(9223372036854775807LL)", "(-9223372036854775807LL - 1LL)", "unsigned long long"),
            ("long long", "(9223372036854775807LL)", "(-9223372036854775807LL - 1LL)", "unsigned long long"),
            ("unsigned char", "(255ULL)", "(@TACC@)0", "unsigned int"),
            ("unsigned short", "(65535ULL)", "(@TACC@)0", "unsigned int"),
            ("unsigned int", "(4294967295ULL)", "(@TACC@)0", "unsigned int"),
            ("unsigned long long", "(18446744073709551615ULL)", "(@TACC@)0", "unsigned long long"),
            ("unsigned long long", "(18446744073709551615ULL)", "(@TACC@)0", "unsigned long long"),
        ];
        for (acc, (cname, min, max, arith)) in INTEGER_ACCS.into_iter().zip(expected) {
            assert_eq!((acc.cname, acc.min_init, acc.max_init), (cname, min, max));
            assert_eq!(acc.zero, SCALAR_ZERO);
            assert_eq!(acc.one, "(@TACC@)1");
            assert_eq!(unsigned_arith_cname(acc.cname), arith);
        }
        assert_eq!(<isize as ReduceAcc>::SPEC.cname, <i64 as ReduceAcc>::SPEC.cname);
        assert_eq!(<usize as ReduceAcc>::SPEC.cname, <u64 as ReduceAcc>::SPEC.cname);
    }

    #[test]
    fn integer_folds_use_unsigned_arithmetic_and_direct_extrema() {
        for acc in INTEGER_ACCS {
            let arith = unsigned_arith_cname(acc.cname);
            for op in [UnaryOp::Sum, UnaryOp::Prod] {
                let fold = op.fold(acc.cname, &acc);
                let comb = op.comb(&acc);
                assert!(fold.contains(&format!("({arith})(A)")), "{fold}");
                assert!(fold.contains(&format!("({arith})(X)")), "{fold}");
                assert!(comb.contains(&format!("({arith})(A)")), "{comb}");
                assert!(comb.contains(&format!("({arith})(B)")), "{comb}");
            }
            for op in [UnaryOp::Min, UnaryOp::Max] {
                assert!(op.fold(acc.cname, &acc).contains(" ? "));
                assert!(op.comb(&acc).contains(" ? "));
                assert!(!op.fold(acc.cname, &acc).contains("RSTSR_"));
                assert!(!op.comb(&acc).contains("RSTSR_"));
                assert_eq!(op.preamble(&acc), "");
            }
        }
    }

    #[test]
    fn rendered_vector_templates_are_complete() {
        for (tin, guard) in [("float", true), ("double", true)] {
            for op in [UnaryOp::Sum, UnaryOp::Min, UnaryOp::Max, UnaryOp::Mean, UnaryOp::Prod, UnaryOp::L2Norm] {
                let acc = if tin == "float" { <f32 as ReduceAcc>::SPEC } else { SCALAR_ACC };
                let element = element_cast(op, tin, &acc).unwrap();
                let vin = render_vec_in(op, &acc, "entry_in", tin, tin, 64, 256, 1, &element);
                let vout = render_vec_out(op, &acc, "entry_out", tin, tin, 256, 1, &element);
                for src in [&vin, &vout] {
                    assert!(!src.contains('@'), "{op:?} {tin}: unresolved token");
                    assert!(src.contains("rstsr_load4"));
                }
                assert!(vin.contains("RSTSR_FOLD"));
                assert!(vout.contains("rstsr_store4"));
                assert!(vload_helpers(tin, false).contains("rstsr_load4"));
                assert!(vload_helpers(tin, true).contains("rstsr_store4"));
                assert!(guard);
            }
        }
    }

    #[test]
    fn rendered_integer_templates_are_complete() {
        for acc in INTEGER_ACCS {
            for op in [UnaryOp::Sum, UnaryOp::Prod, UnaryOp::Min, UnaryOp::Max] {
                let element = element_cast(op, acc.cname, &acc).unwrap();
                let entry = render_entry(op, &acc, "entry", acc.cname, acc.cname, 32, 32, 1, 4, &element);
                let warp = render_combine(op, &acc, "warp", acc.cname, true);
                let thread = render_combine(op, &acc, "thread", acc.cname, false);
                for src in [&entry, &warp, &thread] {
                    assert!(!src.contains('@'), "{op:?} {}: unresolved token", acc.cname);
                }
                assert!(entry.contains("RSTSR_FOLD"));
                assert!(warp.contains("RSTSR_COMB") && thread.contains("RSTSR_COMB"));
                if matches!(op, UnaryOp::Sum | UnaryOp::Prod) {
                    let arith = unsigned_arith_cname(acc.cname);
                    for src in [&entry, &warp, &thread] {
                        assert!(src.contains(&format!("({arith})(A)")), "{src}");
                    }
                    assert!(entry.contains(&format!("({arith})(X)")));
                    assert!(warp.contains(&format!("({arith})(B)")));
                    assert!(thread.contains(&format!("({arith})(B)")));
                } else {
                    for src in [&entry, &warp, &thread] {
                        assert!(!src.contains("fmin") && !src.contains("fmax") && !src.contains("RSTSR_MIN"));
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_dtype_element_casts_render_once_before_arithmetic() {
        let pairs = [
            ("bool", "int", <i32 as ReduceAcc>::SPEC),
            ("long long", "signed char", <i8 as ReduceAcc>::SPEC),
            ("double", "int", <i32 as ReduceAcc>::SPEC),
            ("int", "float", <f32 as ReduceAcc>::SPEC),
            ("double", "rstsr_c64", <Complex<f64> as ReduceAcc>::SPEC),
            ("rstsr_c64", "rstsr_c32", <Complex<f32> as ReduceAcc>::SPEC),
            ("rstsr_c32", "rstsr_c64", <Complex<f64> as ReduceAcc>::SPEC),
            ("__half", "float", <f32 as ReduceAcc>::SPEC),
        ];
        let mut sources = Vec::new();
        for (tin, tout, acc) in pairs {
            for op in [UnaryOp::Sum, UnaryOp::Prod, UnaryOp::Mean] {
                let cast = element_cast(op, tin, &acc).unwrap();
                let src = render_entry(op, &acc, "entry", tin, tout, 32, 32, 1, 4, &cast);
                assert!(!src.contains('@'), "{op:?} {tin} -> {tout}");
                assert!(src.contains(&format!("#define RSTSR_ELEMENT(X)  ({cast})")), "{src}");
                assert!(src.find("RSTSR_ELEMENT(X)").unwrap() < src.find("RSTSR_FOLD(A, X)").unwrap());
                // Fast arm: four unrolled chains plus the plain arm; general arm: four-chain
                // incremental path plus its plain fallback and the small-run division fallback.
                assert_eq!(src.matches("RSTSR_ELEMENT(ap[").count(), 16, "{op:?} {tin} -> {tout}");
                if is_int_cname(tout) && !matches!(op, UnaryOp::Mean) {
                    let arith = unsigned_arith_cname(tout);
                    assert!(src.contains(&format!("({arith})(A)")), "{src}");
                    assert!(src.contains(&format!("({arith})(X)")), "{src}");
                }
                sources.push(src);
            }
        }
        for (i, src) in sources.iter().enumerate() {
            assert!(sources.iter().skip(i + 1).all(|other| other != src), "mixed-pair sources must be distinct");
        }
    }

    #[test]
    fn non_arithmetic_rows_do_not_cast_the_element() {
        for op in [UnaryOp::L2Norm, UnaryOp::Min, UnaryOp::Max, UnaryOp::All, UnaryOp::Any, UnaryOp::CountNonZero] {
            assert_eq!(element_cast(op, "rstsr_c64", &COMPLEX_ACC).unwrap(), "(X)", "{op:?}");
        }
        for op in [UnaryOp::Sum, UnaryOp::Prod, UnaryOp::Mean] {
            assert!(element_cast(op, "rstsr_c64", &SCALAR_ACC).is_err(), "{op:?}");
        }
    }
}
