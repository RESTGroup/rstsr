//! `searchsorted` kernel: one thread per output, grid-stride binary search over `x1`.
//!
//! The generated kernel calls the shared comparator primitive [`SORT_CMP3_FN`] for the ascending
//! CPU `ExtSortCmp` value order and the generated [`SEARCH_BOUND_FN`] bound helper for each key.
//! Ordering, validation, sorter handling and streams live in [`crate::search_ops`]; this module
//! owns only source rendering, the shared bound helper and grid geometry.
//!
//! # Reuse
//!
//! [`is_nan_code`] and [`ascending_value_cmp_code`] are the crate-private sort builders; the bound
//! helper is emitted from this module and calls only the comparator (`rstsr_sort_cmp3`) for the
//! pure lower/upper-bound rule (no independent NaN branch). [`SORT_IS_NAN_FN`] is emitted from the
//! same builder for parity and later comparator-based reuse; the search kernel does not call it.
//! Other comparator-based kernels (such as `isin`) may call [`SEARCH_BOUND_FN`] with contiguous
//! gathered values.
//!
//! # Geometry
//!
//! `BLOCK = 256` threads; `blocks = min(ceil(n2 / BLOCK), SEARCH_MAX_BLOCKS)` with
//! `SEARCH_MAX_BLOCKS = 4096`; outputs beyond the grid stride by `gridDim.x * blockDim.x`. There
//! is no static/dynamic shared memory, atomics, warp assumption or synchronization.

use crate::backend::BACKEND_LOWER as backend;
use crate::prelude_dev::*;

use super::reduce_plan::BLOCK;
use super::reduce_unary::render;
use super::sort::{ascending_value_cmp_code, is_nan_code, SORT_CMP3_FN};

/// Entry symbol of the generated `searchsorted` kernel.
pub(crate) const SEARCH_ENTRY: &str = "rstsr_searchsorted";
/// Fixed name of the generated, crate-private lower/upper-bound device helper.
pub(crate) const SEARCH_BOUND_FN: &str = "rstsr_search_bound";
/// Threads per block for the search launch.
pub(crate) const SEARCH_BLOCK: usize = BLOCK;
/// Upper bound on launched blocks; larger output counts use grid-stride.
pub(crate) const SEARCH_MAX_BLOCKS: usize = 4096;

/// Number of blocks launched for `n2` outputs (`0` for an empty output).
pub(crate) fn search_grid_blocks(n2: usize) -> usize {
    n2.div_ceil(SEARCH_BLOCK).min(SEARCH_MAX_BLOCKS)
}

/// Device lower/upper bound over the (optionally sorter-permuted) rank-1 sequence `x1`.
///
/// `side_right == 0` (left): moves right iff `cmp(x, key) == -1`; `side_right != 0` (right): moves
/// right iff `cmp(x, key) != 1`. `sorter == NULL` searches `x1` directly. With `n1 == 0` the loop
/// is skipped and `0` is returned without dereferencing `x1` or `sorter`.
pub(crate) fn render_search_bound_code(tin: &str) -> String {
    format!(
        r#"__device__ rstsr_usz {SEARCH_BOUND_FN}(
    const {tin}* x1, rstsr_usz x1_off, rstsr_isz x1_stride,
    const rstsr_usz* sorter, rstsr_usz n1, {tin} key, int side_right)
{{
    rstsr_usz lo = 0;
    rstsr_usz hi = n1;
    while (lo < hi) {{
        const rstsr_usz mid = lo + (hi - lo) / 2;
        const rstsr_usz pos = sorter ? sorter[mid] : mid;
        const {tin} xv = x1[x1_off + (rstsr_isz)pos * x1_stride];
        const int c = {SORT_CMP3_FN}(xv, key);
        if (side_right ? (c != 1) : (c == -1)) {{ lo = mid + 1; }} else {{ hi = mid; }}
    }}
    return lo;
}}
"#
    )
}

const SEARCH_TEMPLATE: &str = r#"@ISNAN_CODE@
@CMP3_CODE@
@BOUND_CODE@
extern "C" __global__ void @NAME@(
    rstsr_usz* __restrict__ out,
    const @T@* __restrict__ x1,
    rstsr_usz x1_off,
    rstsr_isz x1_stride,
    const @T@* __restrict__ x2,
    int x2_rank,
    const rstsr_usz* __restrict__ x2_shape,
    const rstsr_usz* __restrict__ x2_strides,
    rstsr_usz x2_off,
    const rstsr_usz* __restrict__ sorter,
    rstsr_usz n1,
    rstsr_usz n2,
    int side_right,
    int col_major)
{
    const rstsr_usz step = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;
    for (rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
         lin < n2; lin += step) {
        if (n1 == 0) {
            out[lin] = 0;
            continue;
        }
        const rstsr_usz off = rstsr_iter_offset(lin, x2_rank, x2_shape, x2_strides, x2_off, col_major);
        out[lin] = @BOUND_FN@(x1, x1_off, x1_stride, sorter, n1, x2[off], side_right);
    }
}
"#;

/// Render the complete generated source for the one `searchsorted` entry at C type name `tin`.
///
/// The entry symbol is fixed ([`SEARCH_ENTRY`]); a mismatched `entry` is rejected here before
/// `make_key` can key a source whose symbol disagrees with its requested name.
pub(crate) fn render_search(entry: &str, tin: &str) -> Result<String> {
    if entry != SEARCH_ENTRY {
        return rstsr_raise!(InvalidLayout, "{backend} searchsorted: entry symbol must be {SEARCH_ENTRY}, got {entry}");
    }
    let isnan = is_nan_code(tin);
    let cmp3 = ascending_value_cmp_code(tin);
    let bound = render_search_bound_code(tin);
    Ok(render(SEARCH_TEMPLATE, &[
        ("@ISNAN_CODE@", &isnan),
        ("@CMP3_CODE@", &cmp3),
        ("@BOUND_CODE@", &bound),
        ("@BOUND_FN@", SEARCH_BOUND_FN),
        ("@NAME@", entry),
        ("@T@", tin),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::CudaDType;
    use crate::kernels::sort::SORT_IS_NAN_FN;
    use half::{bf16, f16};
    use num::Complex;

    const ALL_CNAMES: [&str; 15] = [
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
    const FLOAT_CNAMES: [&str; 2] = ["float", "double"];
    const HALF_CNAMES: [(&str, &str); 2] = [("__half", "__half2float"), ("__nv_bfloat16", "__bfloat162float")];
    const COMPLEX_CNAMES: [(&str, &str); 2] = [("rstsr_c32", "float"), ("rstsr_c64", "double")];
    const INT_CNAMES: [&str; 9] = [
        "bool",
        "signed char",
        "short",
        "int",
        "long long",
        "unsigned char",
        "unsigned short",
        "unsigned int",
        "unsigned long long",
    ];

    fn includes_for_cname(cname: &str) -> &'static [&'static str] {
        match cname {
            "__half" => <f16 as CudaDType>::INCLUDES,
            "__nv_bfloat16" => <bf16 as CudaDType>::INCLUDES,
            "rstsr_c32" => <Complex<f32> as CudaDType>::INCLUDES,
            "rstsr_c64" => <Complex<f64> as CudaDType>::INCLUDES,
            _ => &[],
        }
    }

    /// The search source reuses exactly the shared comparator/is_nan primitives; no comparator
    /// logic is duplicated here.
    #[test]
    fn search_reuses_sort_comparator_and_predicate_builders() {
        for c in ALL_CNAMES {
            let src = render_search(SEARCH_ENTRY, c).unwrap();
            assert!(src.contains(&is_nan_code(c)), "missing sort is_nan builder for {c}");
            assert!(src.contains(&ascending_value_cmp_code(c)), "missing sort cmp3 builder for {c}");
            assert!(src.contains(&format!("__device__ bool {SORT_IS_NAN_FN}({c} a)")));
            assert!(src.contains(&format!("__device__ int {SORT_CMP3_FN}({c} a, {c} b)")));
            assert!(src.contains(&render_search_bound_code(c)));
        }
    }

    /// The bound helper is a pure comparator lower/upper bound: no independent NaN special case,
    /// exact side mapping, overflow-safe midpoint, sorter ternary and signed x1 stride.
    #[test]
    fn bound_helper_uses_pure_comparator_and_side_mapping() {
        for c in ALL_CNAMES {
            let b = render_search_bound_code(c);
            assert!(b.contains(&format!("const int c = {SORT_CMP3_FN}(xv, key);")), "calls cmp3 for {c}");
            assert!(b.contains("side_right ? (c != 1) : (c == -1)"), "side mapping for {c}");
            assert!(b.contains("const rstsr_usz mid = lo + (hi - lo) / 2;"), "overflow-safe midpoint for {c}");
            assert!(b.contains("const rstsr_usz pos = sorter ? sorter[mid] : mid;"), "sorter ternary for {c}");
            assert!(b.contains("x1[x1_off + (rstsr_isz)pos * x1_stride]"), "x1 addressing for {c}");
            assert!(!b.contains("isnan"), "bound helper must not add a NaN branch for {c}");
            assert!(!b.contains(SORT_IS_NAN_FN), "bound helper must not call is_nan for {c}");
            assert!(b.contains("while (lo < hi)"));
            assert!(b.contains("return lo;"));
            assert!(!b.contains('@'));
        }
    }

    /// Every C name renders a complete source with the fixed entry, exact parameters, grid-stride
    /// loop, `n1==0` zero branch, `rstsr_iter_offset` x2 addressing and no forbidden machinery.
    #[test]
    fn rendered_source_is_complete() {
        let mut sources = Vec::new();
        for c in ALL_CNAMES {
            let src = render_search(SEARCH_ENTRY, c).unwrap();
            assert!(src.contains(&format!("extern \"C\" __global__ void {SEARCH_ENTRY}(")), "entry for {c}");
            assert!(src.contains("rstsr_usz* __restrict__ out"));
            assert!(src.contains(&format!("const {c}* __restrict__ x1")));
            assert!(src.contains(&format!("const {c}* __restrict__ x2")));
            assert!(src.contains("rstsr_usz x1_off"));
            assert!(src.contains("rstsr_isz x1_stride"));
            assert!(src.contains("int x2_rank"));
            assert!(src.contains("const rstsr_usz* __restrict__ x2_shape"));
            assert!(src.contains("const rstsr_usz* __restrict__ x2_strides"));
            assert!(src.contains("rstsr_usz x2_off"));
            assert!(src.contains("const rstsr_usz* __restrict__ sorter"));
            assert!(src.contains("rstsr_usz n1"));
            assert!(src.contains("rstsr_usz n2"));
            assert!(src.contains("int side_right"));
            assert!(src.contains("int col_major"));
            assert!(src.contains("const rstsr_usz step = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;"));
            assert!(src.contains("lin < n2; lin += step"));
            assert!(src.contains("if (n1 == 0)"));
            assert!(src.contains("out[lin] = 0;"));
            assert!(src.contains("continue;"));
            assert!(src.contains("rstsr_iter_offset(lin, x2_rank, x2_shape, x2_strides, x2_off, col_major)"));
            assert!(src.contains(&format!("{SEARCH_BOUND_FN}(x1, x1_off, x1_stride, sorter, n1, x2[off], side_right)")));
            assert!(src.contains("rstsr_usz"));
            assert!(src.contains("rstsr_isz"));
            assert!(!src.contains('@'), "unsubstituted token in {c} source");
            for forbidden in [
                "atomic",
                "cub::",
                "thrust::",
                "hipcub",
                "__shared__",
                "__syncthreads",
                "cooperative_groups",
                "asm(",
                "ptx",
                "extern __shared__",
                "__shfl",
                "fallback",
                "readback",
                "dtoh",
                "devicetocpu",
                "synchronize",
                "rstsr_hip",
                "rstsr_sort_axes",
                "argsort",
                "cfg(",
            ] {
                assert!(!src.to_lowercase().contains(forbidden), "forbidden token {forbidden} in {c} source");
            }
            sources.push(src);
        }
        let unique: std::collections::BTreeSet<&str> = sources.iter().map(|s| s.as_str()).collect();
        assert_eq!(unique.len(), ALL_CNAMES.len(), "every C name class must have a distinct source");

        // Class-specific comparator blocks are spliced verbatim: integer/bool have no `isnan` in
        // the comparator body beyond the shared `(void)a; return false;` predicate.
        for c in INT_CNAMES {
            let src = render_search(SEARCH_ENTRY, c).unwrap();
            assert!(src.contains("(void)a;"));
            assert!(src.contains("return false;"));
        }
        for c in FLOAT_CNAMES {
            assert!(render_search(SEARCH_ENTRY, c).unwrap().contains("isnan(a) || isnan(b)"));
        }
        for (c, promote) in HALF_CNAMES {
            let src = render_search(SEARCH_ENTRY, c).unwrap();
            assert!(src.contains(&format!("const float fa = {promote}(a);")));
            assert!(src.contains(&format!("return isnan({promote}(a));")));
        }
        for (c, real) in COMPLEX_CNAMES {
            let src = render_search(SEARCH_ENTRY, c).unwrap();
            assert!(src.contains(&format!("const {real} ar = a.re, ai = a.im, br = b.re, bi = b.im;")));
            assert!(src.contains("if (ar < br)"));
            assert!(src.contains("if (ai < bi || (isnan(bi) && !isnan(ai)))"));
        }
    }

    /// Aliases share C names and therefore render identical sources; `make_key` keys only
    /// name/source/arch/options, so alias keys are identical.
    #[test]
    fn alias_cnames_render_identically() {
        assert_eq!(<i64 as CudaDType>::CNAME, <isize as CudaDType>::CNAME);
        assert_eq!(<u64 as CudaDType>::CNAME, <usize as CudaDType>::CNAME);
        assert_eq!(
            render_search(SEARCH_ENTRY, <i64 as CudaDType>::CNAME).unwrap(),
            render_search(SEARCH_ENTRY, <isize as CudaDType>::CNAME).unwrap()
        );
        assert_eq!(
            render_search(SEARCH_ENTRY, <u64 as CudaDType>::CNAME).unwrap(),
            render_search(SEARCH_ENTRY, <usize as CudaDType>::CNAME).unwrap()
        );
    }

    /// `render_search` rejects a mismatched entry symbol and renders no source for it; `make_key`
    /// repeats the entry check on hardware (GPU-free `--lib` cannot construct `CudaOrdinalObj`).
    #[test]
    fn renderer_enforces_fixed_entry_symbol() {
        assert!(render_search("rstsr_wrong", "double").is_err());
        let err = render_search("rstsr_wrong", "double").unwrap_err();
        assert!(format!("{err:?}").contains("entry symbol"), "unexpected error: {err:?}");
        assert!(render_search(SEARCH_ENTRY, "double").is_ok());
    }

    /// Source assembly splices half/bf16/complex includes once and preserves the entry, bound
    /// helper and shared comparator primitives; the complex marker disappears and no placeholder
    /// survives.
    #[test]
    fn assembled_source_splices_includes_for_all_cnames() {
        let complex_marker = "// Complex-math prelude for rstsr-cuda generated kernels.";
        for c in ALL_CNAMES {
            let body = render_search(SEARCH_ENTRY, c).unwrap();
            let includes = includes_for_cname(c);
            let src = crate::kernel::assemble_source(includes, &body);
            assert!(src.contains(&format!("void {SEARCH_ENTRY}(")));
            assert!(src.contains(&format!("rstsr_usz {SEARCH_BOUND_FN}(")));
            assert!(src.contains(&format!("int {SORT_CMP3_FN}(")));
            assert!(src.contains("rstsr_iter_offset("));
            assert!(!src.contains("@"));
            if matches!(c, "rstsr_c32" | "rstsr_c64") {
                assert!(src.contains(complex_marker), "complex header missing for {c}");
                assert!(!src.contains("@RSTSR_COMPLEX_HEADER@"));
                assert_eq!(src.matches(complex_marker).count(), 1, "complex header duplicated for {c}");
            }
            if matches!(c, "__half" | "__nv_bfloat16") {
                assert!(src.contains("cuda_fp16.h") || src.contains("cuda_bf16.h"), "half header missing for {c}");
            }
        }
    }

    /// Grid cap and grid-stride coverage: block count is capped at 4096 and never zero for a
    /// nonempty output; the cap boundary is 4096 * 256 = 1,048,576.
    #[test]
    fn grid_blocks_are_capped_and_fit_u32() {
        assert_eq!(search_grid_blocks(0), 0);
        assert_eq!(search_grid_blocks(1), 1);
        assert_eq!(search_grid_blocks(255), 1);
        assert_eq!(search_grid_blocks(256), 1);
        assert_eq!(search_grid_blocks(257), 2);
        assert_eq!(search_grid_blocks(1024), 4);
        assert_eq!(search_grid_blocks(1025), 5);
        assert_eq!(search_grid_blocks(1_048_576), 4096);
        assert_eq!(search_grid_blocks(1_048_577), 4096);
        assert_eq!(search_grid_blocks(usize::MAX), 4096);
        assert!(search_grid_blocks(usize::MAX) <= u32::MAX as usize);
    }

    /// The generated constant is 4096 and the block is 256; the grid-stride loop is required to
    /// reach outputs beyond the cap.
    #[test]
    fn geometry_constants_match_contract() {
        assert_eq!(SEARCH_MAX_BLOCKS, 4096);
        assert_eq!(SEARCH_BLOCK, 256);
        let src = render_search(SEARCH_ENTRY, "int").unwrap();
        assert!(src.contains("lin += step"));
    }
}
