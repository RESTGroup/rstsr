//! `cumsum`/`cumprod`: the one reduction-shaped op whose every prefix is an output.
//!
//! # Why this is not a `ReducePlanK` job
//!
//! A reduction produces one value per output and can reorder freely — that freedom is what the
//! butterfly and the `lanes` knob are for. A scan produces `n` values per line, so there is no
//! reduction plan and no `classify_reduce_k`: the geometry is one block per line, and the
//! arithmetic inside the block is a Hillis–Steele scan followed by a per-warp carry. That grouping
//! remains part of the implementation, not a fixed left-to-right arithmetic contract: floating
//! parity is tolerance-based, while integer arithmetic is exact modulo the output width.
//!
//! ```text
//! warp 0: [x0 x1 x2 ... x15]  -> inclusive scan within the warp
//! warp 1: [x16 ... x31]       -> inclusive scan within the warp
//!         wsum[w] = last lane of warp w            (each warp's total)
//!         wsum  := exclusive prefix of wsum, seeded by `carry`  (thread 0, serially)
//!         out   := x + wsum[warp]                  (each element gains every earlier warp)
//!         carry := total of the whole block        (seed for the next chunk)
//! ```
//!
//! The `carry` is what makes an arbitrarily long axis work: the block walks the line in chunks of
//! `BLOCK` and each chunk starts from the total of the previous one. There is no length cap and no
//! second kernel — the price is that the per-chunk carry is serial, so a 10⁶-long scan is ~4000
//! serial steps per line rather than a decoupled-scan's ~2. That is the honest trade for the shapes
//! REST uses (a few dozen elements along the scan axis), and it is recorded rather than hidden.
//!
//! # The line offset is computed, not assumed
//!
//! A line is "everything but the scan axis", so its base offset is a function of the rest
//! multi-index, and the input and output have *different* strides there (the output is a fresh
//! array with the scan axis possibly grown). So the kernel takes both rest layouts as
//! `(shape, strides, offset)` triples and decomposes `blockIdx.x` twice — the same
//! `rstsr_index_to_offset` the elementwise kernels use. That is why this handles any axis of any
//! layout without a contiguity precondition: rank-2, rank-3, transposed views and a nonzero offset
//! all resolve through the same helper.
//!
//! Complex operands shuffle their real and imaginary components independently, then reconstruct
//! the pair before the lane guard. Every lane participates in every full-mask shuffle.

use crate::backend::BACKEND_LOWER as backend;
use crate::dtype::{is_complex_cname, is_int_cname, CudaDType};
use crate::kernels_ops::cast_expr_c;
use crate::prelude_dev::*;

use super::reduce_unary::render;

/// Which scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanOp {
    Sum,
    Prod,
}

impl ScanOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sum => "cumsum",
            Self::Prod => "cumprod",
        }
    }

    /// The identity, which is what the out-of-range tail lanes carry and what `include_initial`
    /// writes at position 0. It must be the operation's neutral element or the carry is wrong.
    fn init(self, cname: &str) -> String {
        if is_complex_cname(cname) {
            let real = if cname == "rstsr_c32" { "float" } else { "double" };
            let (re, im) = match self {
                Self::Sum => ("0.0", "0.0"),
                Self::Prod => ("1.0", "0.0"),
            };
            format!("rstsr_make_complex(({real}){re}, ({real}){im})")
        } else {
            match self {
                Self::Sum => "(@TO@)0".to_string(),
                Self::Prod => "(@TO@)1".to_string(),
            }
        }
    }

    /// `RSTSR_SCAN_OP(x, y)`. Written as a macro body over the *parameters*, because a body that
    /// names something else is exactly the failure that cost a hardware round trip in
    /// [`super::reduce_pair`].
    fn op(self, tout: &str) -> String {
        if is_int_cname(tout) {
            let arith = super::reduce_unary::unsigned_arith_cname(tout);
            return match self {
                Self::Sum => format!("(({arith})(x) + ({arith})(y))"),
                Self::Prod => format!("(({arith})(x) * ({arith})(y))"),
            };
        }
        match self {
            Self::Sum => "((x) + (y))".to_string(),
            Self::Prod => "((x) * (y))".to_string(),
        }
    }
}

const SCAN_ENTRY: &str = r#"
#define RSTSR_SCAN_OP(x, y) (@OP@)
#define RSTSR_SHFL_UP_SCALAR(M, V, O) __shfl_up_sync((M), (V), (O))
#define RSTSR_SHFL_UP_COMPLEX(M, V, O) rstsr_make_complex( \
    __shfl_up_sync((M), (V).re, (O)), __shfl_up_sync((M), (V).im, (O)))
#define RSTSR_SHFL_UP(M, V, O) (@SHFL@(M, V, O))
#define RSTSR_SCAN_CAST(X) (@CAST@)

extern "C" __global__ void @NAME@(
    @TO@* __restrict__ out,
    const @TI@* __restrict__ a,
    int rrank,                       // rank of the "everything but the scan axis" layout
    const rstsr_usz* oshape,         // its shape (shared by input and output)
    const rstsr_usz* ostrides,       // output rest strides
    rstsr_usz ooffset,               // output rest base offset
    const rstsr_usz* istrides,       // input rest strides
    rstsr_usz ioffset,               // input rest base offset
    rstsr_usz size_m,                // scan length
    rstsr_isz step_in,               // input element step along the scan axis
    rstsr_isz step_out,              // output element step along the scan axis
    int include_initial)
{
    const rstsr_usz lin = (rstsr_usz)blockIdx.x;
    const rstsr_usz obase = rstsr_index_to_offset(lin, rrank, oshape, ostrides, ooffset);
    const rstsr_usz ibase = rstsr_index_to_offset(lin, rrank, oshape, istrides, ioffset);

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const rstsr_usz span = (rstsr_usz)blockDim.x;

    __shared__ @TO@ wsum[@MAXW@];
    __shared__ @TO@ carry;

    if (tid == 0) { carry = @INIT@; }

    // The prefix at position 0 is the identity, and it is written once — writing it inside the loop
    // would rewrite it for every chunk.
    if (include_initial && tid == 0) { out[obase] = @INIT@; }
    __syncthreads();

    for (rstsr_usz base = 0; base < size_m; base += span) {
        const rstsr_usz idx = base + (rstsr_usz)tid;
        // Tail lanes carry the identity and still take part: the warp scan is a shuffle, so a
        // `return` here would leave the warp's remaining lanes reading undefined values.
        @TO@ x = (idx < size_m) ? RSTSR_SCAN_CAST(a[ibase + (rstsr_isz)idx * step_in]) : @INIT@;

        // Inclusive scan within the warp (`__shfl_up_sync` gives lane-off's value; lanes below
        // `off` must not take it).
        for (int off = 1; off < 32; off <<= 1) {
            const @TO@ y = RSTSR_SHFL_UP(RSTSR_WARP_MASK, x, off);
            if (lane >= off) { x = RSTSR_SCAN_OP(x, y); }
        }

        // Turn the per-warp totals into exclusive prefixes, seeded by the previous chunks' total.
        if (lane == 31) { wsum[wid] = x; }
        __syncthreads();
        if (tid == 0) {
            @TO@ s = carry;
            for (int w = 0; w < nw; ++w) {
                const @TO@ t = wsum[w];
                wsum[w] = s;
                s = RSTSR_SCAN_OP(s, t);
            }
            carry = s;
        }
        __syncthreads();
        x = RSTSR_SCAN_OP(x, wsum[wid]);

        if (idx < size_m) {
            const rstsr_usz o = obase
                + (rstsr_isz)(idx + (include_initial ? (rstsr_usz)1 : (rstsr_usz)0)) * step_out;
            out[o] = x;
        }
        // `wsum` and `carry` are reused by the next chunk; the barrier keeps a fast warp from
        // overwriting them while a slow one is still reading.
        __syncthreads();
    }
}
"#;

/// Render the entry. Producer substitutions (`@CAST@`, `@INIT@`) precede the type tokens they may
/// contain, so no generated token reaches the compiler.
fn render_scan(op: ScanOp, name: &str, tin: &str, tout: &str) -> Result<String> {
    let maxw = super::reduce_unary::MAX_WARPS_PER_BLOCK.to_string();
    let init = op.init(tout);
    let cast = cast_expr_c(tin, tout, "X")?;
    let scan_op = op.op(tout);
    let shfl = if is_complex_cname(tout) { "RSTSR_SHFL_UP_COMPLEX" } else { "RSTSR_SHFL_UP_SCALAR" };
    Ok(render(SCAN_ENTRY, &[
        ("@NAME@", name),
        ("@OP@", &scan_op),
        ("@CAST@", &cast),
        ("@INIT@", &init),
        ("@SHFL@", shfl),
        ("@TI@", tin),
        ("@TO@", tout),
        ("@MAXW@", maxw.as_str()),
    ]))
}

/// Launch one scan.
///
/// `lm` is the input's "everything but the scan axis" layout, `lo_rest` the output's; both carry
/// the offset of their own base pointer, and both describe the *same* multi-index set, which is
/// what makes `blockIdx.x` mean the same line on the two sides.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_launch<TIn, TOut>(
    device: &DeviceCuda,
    op: ScanOp,
    c: &mut CudaBuffer<MaybeUninit<TOut>>,
    lo_rest: &Layout<IxD>,
    a: &CudaBuffer<TIn>,
    lm: &Layout<IxD>,
    size_m: usize,
    step_in: isize,
    step_out: isize,
    include_initial: bool,
) -> Result<()>
where
    TIn: CudaDType,
    TOut: CudaDType,
{
    use crate::kernels_ops::{FlatLayout, LayoutPack};

    let n_lines = lm.size();
    if n_lines == 0 {
        return Ok(());
    }

    let exec = device.stream();
    let _ga = crate::kernel::order_input(a, exec)?;

    let entry = format!("rstsr_{}", op.name());
    let body = render_scan(op, &entry, TIn::CNAME, TOut::CNAME)?;
    let mut includes: Vec<&'static str> = TIn::INCLUDES.to_vec();
    for inc in TOut::INCLUDES.iter().copied() {
        if !includes.contains(&inc) {
            includes.push(inc);
        }
    }
    let src = crate::kernel::assemble_source(&includes, &body);
    // `make_key`'s name is the **symbol** looked up in the module, not a cache label: passing the
    // bare `cumsum` here compiled the kernel and then failed to find it
    // (`CUDA_ERROR_NOT_FOUND, "named symbol not found"`), because the entry is `rstsr_cumsum`.
    let key = crate::kernel::make_key(device.ordinal_obj(), &entry, &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;

    let lo_f = FlatLayout::of(lo_rest);
    let li_f = FlatLayout::of(lm);
    let pack = LayoutPack::new(exec, &[(&lo_f, true), (&li_f, false)])?;

    // SAFETY: `MaybeUninit<T>` and `T` are layout-identical; every element of the output is written
    // exactly once (each line writes its `size_m` positions, plus the initial one when asked).
    let c_typed: &mut CudaBuffer<TOut> =
        unsafe { &mut *(c as *mut CudaBuffer<MaybeUninit<TOut>> as *mut CudaBuffer<TOut>) };

    let block = super::reduce_plan::BLOCK;
    let grid = n_lines;
    if grid > u32::MAX as usize {
        rstsr_raise!(UnImplemented, "{backend} {}: grid exceeds u32", op.name())?;
    }

    crate::kernel::FlatLaunch::new(exec, &f, grid)
        .arg_buf(c_typed)
        .arg_buf(a)
        .arg_i32(lo_rest.ndim() as i32)
        .arg_u64(pack.shapes[0])
        .arg_u64(pack.strides[0])
        .arg_usize(lo_f.offset)
        .arg_u64(pack.strides[1])
        .arg_usize(li_f.offset)
        .arg_usize(size_m)
        .arg_bytes(&step_in.to_ne_bytes())
        .arg_bytes(&step_out.to_ne_bytes())
        .arg_i32(include_initial as i32)
        .explicit_shape((grid as u32, 1, 1), (block as u32, 1, 1))
        .launch()?;

    let _go = crate::kernel::order_output(c, exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The identities are what the tail lanes and the `include_initial` slot carry, so a wrong one
    /// is a wrong answer everywhere rather than in an edge case.
    #[test]
    fn identities_are_neutral() {
        assert_eq!(ScanOp::Sum.init("double"), "(@TO@)0");
        assert_eq!(ScanOp::Prod.init("double"), "(@TO@)1");
        assert_eq!(ScanOp::Sum.init("rstsr_c32"), "rstsr_make_complex((float)0.0, (float)0.0)");
        assert_eq!(ScanOp::Prod.init("rstsr_c64"), "rstsr_make_complex((double)1.0, (double)0.0)");
        assert!(ScanOp::Sum.op("double").contains("(x)") && ScanOp::Sum.op("double").contains("(y)"));
        assert!(ScanOp::Prod.op("double").contains('*'));
    }

    /// Render with real substitutions and read it — the cheap substitute for a GPU round trip.
    #[test]
    fn rendered_source_is_complete() {
        let mut sources = Vec::new();
        let inputs = [
            "bool",
            "signed char",
            "short",
            "int",
            "long long",
            "unsigned char",
            "unsigned short",
            "unsigned int",
            "unsigned long long",
            "float",
            "double",
            "__half",
            "__nv_bfloat16",
            "rstsr_c32",
            "rstsr_c64",
        ];
        let outputs = [
            "signed char",
            "short",
            "int",
            "long long",
            "unsigned char",
            "unsigned short",
            "unsigned int",
            "unsigned long long",
            "float",
            "double",
            "rstsr_c32",
            "rstsr_c64",
        ];
        for tin in inputs {
            for tout in outputs {
                if is_complex_cname(tin) && !is_complex_cname(tout) {
                    continue;
                }
                for op in [ScanOp::Sum, ScanOp::Prod] {
                    let src = render_scan(op, &format!("rstsr_{}", op.name()), tin, tout).unwrap();
                    assert!(!src.contains('@'), "{} {tin} -> {tout}: unsubstituted token", op.name());
                    assert!(src.contains(&format!("const {tin}* __restrict__ a")), "{src}");
                    assert!(src.contains(&format!("{tout}* __restrict__ out")), "{src}");
                    assert_eq!(src.matches("RSTSR_SCAN_OP(").count(), 4, "{}: scan op sites", op.name());
                    assert!(!src.contains("if (idx >= size_m) return"), "{}: early return", op.name());
                    assert_eq!(src.matches("__syncthreads()").count(), 4, "{}: barriers", op.name());
                    assert!(src.contains("RSTSR_SHFL_UP(RSTSR_WARP_MASK, x, off)"));
                    assert!(!src.contains("__shfl_down_sync"));
                    assert!(src.contains("RSTSR_SCAN_CAST(a[ibase + (rstsr_isz)idx * step_in])"));
                    assert_eq!(src.matches(&op.init(tout).replace("@TO@", tout)).count(), 3);
                    if is_complex_cname(tout) {
                        assert!(src.contains("#define RSTSR_SHFL_UP(M, V, O) (RSTSR_SHFL_UP_COMPLEX(M, V, O))"));
                        assert_eq!(src.matches("__shfl_up_sync(").count(), 3);
                        assert!(
                            src.find("__shfl_up_sync((M), (V).re, (O))").unwrap()
                                < src.find("__shfl_up_sync((M), (V).im, (O))").unwrap()
                        );
                        assert!(src.contains("if (lane >= off) { x = RSTSR_SCAN_OP(x, y); }"));
                        assert!(!src.contains(&format!("({tout})(rstsr_make_complex")));
                    } else {
                        assert!(src.contains("#define RSTSR_SHFL_UP(M, V, O) (RSTSR_SHFL_UP_SCALAR(M, V, O))"));
                        assert_eq!(src.matches("__shfl_up_sync(").count(), 3);
                    }
                    if is_int_cname(tout) {
                        assert!(src.contains(&format!("#define RSTSR_SCAN_OP(x, y) ({})", op.op(tout))));
                    }
                    sources.push(src);
                }
            }
        }
        for (i, src) in sources.iter().enumerate() {
            assert!(sources.iter().skip(i + 1).all(|other| other != src), "sources must be distinct");
        }
    }

    #[test]
    fn render_rejects_complex_to_real_and_preserves_width_aliases() {
        for op in [ScanOp::Sum, ScanOp::Prod] {
            assert!(render_scan(op, "entry", "rstsr_c64", "double").is_err());
        }
        assert_eq!(<isize as CudaDType>::CNAME, <i64 as CudaDType>::CNAME);
        assert_eq!(<usize as CudaDType>::CNAME, <u64 as CudaDType>::CNAME);
        let aliased = render_scan(ScanOp::Sum, "entry", "long long", "long long").unwrap();
        let canonical =
            render_scan(ScanOp::Sum, "entry", <i64 as CudaDType>::CNAME, <i64 as CudaDType>::CNAME).unwrap();
        assert_eq!(aliased, canonical);
    }
}
