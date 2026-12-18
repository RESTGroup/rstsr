//! `isin` membership kernel: one thread per output, grid-stride binary search over sorted `x2`.
//!
//! The generated kernel calls the shared comparator primitives ([`SORT_CMP3_FN`] and
//! [`SORT_IS_NAN_FN`]) and the generated [`SEARCH_BOUND_FN`] lower bound over a flat,
//! ascending-sorted gather of `x2`. A NaN key is rejected by the explicit `rstsr_sort_is_nan`
//! guard before the search (NaN is never a member); a non-NaN key uses the pure comparator lower
//! bound and then checks `rstsr_sort_cmp3(values[pos], key) == 0`, which is value equality for
//! every supported dtype (`ExtSortCmp` Equal is exactly `==` on non-NaN values). The final
//! boolean is XORed with `invert` on the single write.
//!
//! `m == 0` is the first branch in the loop body: it writes `invert` without reading `x1`, so a
//! direct call with an empty `x2` performs no `x1` address calculation or read. `x1` is addressed
//! through `rstsr_iter_offset` (rank 0 returns the base offset directly), covering arbitrary valid
//! layouts and both device default orders without materialization.
//!
//! Ordering, validation and streams live in [`crate::isin_ops`]; this module owns only source
//! rendering, the shared bound-helper composition and grid geometry.
//!
//! # Geometry
//!
//! `BLOCK = 256` threads; `blocks = min(ceil(n1 / BLOCK), ISIN_MAX_BLOCKS)` with
//! `ISIN_MAX_BLOCKS = 4096`; outputs beyond the grid stride by `gridDim.x * blockDim.x`. There is
//! no static/dynamic shared memory, atomics, warp assumption, CUB/Thrust call or synchronization.

use crate::backend::BACKEND_LOWER as backend;
use crate::prelude_dev::*;

use super::reduce_plan::BLOCK;
use super::reduce_unary::render;
use super::search::{render_search_bound_code, SEARCH_BOUND_FN};
use super::sort::{ascending_value_cmp_code, is_nan_code, SORT_CMP3_FN, SORT_IS_NAN_FN};

/// Entry symbol of the generated `isin` kernel.
pub(crate) const ISIN_ENTRY: &str = "rstsr_isin";
/// Threads per block for the membership launch.
pub(crate) const ISIN_BLOCK: usize = BLOCK;
/// Upper bound on launched blocks; larger output counts use grid-stride.
pub(crate) const ISIN_MAX_BLOCKS: usize = 4096;

/// Number of blocks launched for `n1` outputs (`0` for an empty output).
pub(crate) fn isin_grid_blocks(n1: usize) -> usize {
    n1.div_ceil(ISIN_BLOCK).min(ISIN_MAX_BLOCKS)
}

const ISIN_TEMPLATE: &str = r#"@ISNAN_CODE@
@CMP3_CODE@
@BOUND_CODE@
extern "C" __global__ void @NAME@(
    bool* __restrict__ out,
    const @T@* __restrict__ x1,
    int x1_rank,
    const rstsr_usz* __restrict__ x1_shape,
    const rstsr_usz* __restrict__ x1_strides,
    rstsr_usz x1_off,
    const @T@* __restrict__ sorted,
    rstsr_usz m,
    rstsr_usz n1,
    int invert,
    int col_major)
{
    const rstsr_usz step = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;
    for (rstsr_usz lin = (rstsr_usz)blockIdx.x * (rstsr_usz)blockDim.x + (rstsr_usz)threadIdx.x;
         lin < n1; lin += step) {
        if (m == 0) {
            out[lin] = (bool)(invert != 0);
            continue;
        }
        const rstsr_usz off = rstsr_iter_offset(lin, x1_rank, x1_shape, x1_strides, x1_off, col_major);
        const @T@ key = x1[off];
        if (@ISNAN_FN@(key)) {
            out[lin] = (bool)(invert != 0);
            continue;
        }
        const rstsr_usz pos = @BOUND_FN@(sorted, (rstsr_usz)0, (rstsr_isz)1, (const rstsr_usz*)0, m, key, 0);
        // Evaluate equality outside the short-circuit condition; NVRTC 13.2 miscompiles
        // signed-char loads under it. Clamp the index so the unconditional load stays in bounds.
        const bool in_range = (pos < m);
        const rstsr_usz check_pos = in_range ? pos : (rstsr_usz)0;
        const bool eq = (@CMP3_FN@(sorted[check_pos], key) == 0);
        const bool found = in_range && eq;
        out[lin] = (bool)(found ^ (invert != 0));
    }
}
"#;

/// Render the complete generated source for the one `isin` entry at C type name `tin`.
///
/// The entry symbol is fixed ([`ISIN_ENTRY`]); a mismatched `entry` is rejected here before
/// `make_key` can key a source whose symbol disagrees with its requested name. The bound helper is
/// reused verbatim from [`super::search`], and the comparator/NaN primitives from [`super::sort`];
/// no comparator logic is duplicated in this module.
pub(crate) fn render_isin(entry: &str, tin: &str) -> Result<String> {
    if entry != ISIN_ENTRY {
        return rstsr_raise!(InvalidLayout, "{backend} isin: entry symbol must be {ISIN_ENTRY}, got {entry}");
    }
    let isnan = is_nan_code(tin);
    let cmp3 = ascending_value_cmp_code(tin);
    let bound = render_search_bound_code(tin);
    Ok(render(ISIN_TEMPLATE, &[
        ("@ISNAN_CODE@", &isnan),
        ("@CMP3_CODE@", &cmp3),
        ("@BOUND_CODE@", &bound),
        ("@ISNAN_FN@", SORT_IS_NAN_FN),
        ("@CMP3_FN@", SORT_CMP3_FN),
        ("@BOUND_FN@", SEARCH_BOUND_FN),
        ("@NAME@", entry),
        ("@T@", tin),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::CudaDType;
    use crate::kernels::search::render_search_bound_code;
    use crate::kernels::sort::{ascending_value_cmp_code, is_nan_code, SORT_CMP3_FN, SORT_IS_NAN_FN};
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

    /// Source rendering reuses exactly the shared comparator/is_nan/bound builders; no comparator
    /// or bound logic is duplicated here.
    #[test]
    fn isin_reuses_sort_comparator_nan_and_search_bound_builders() {
        for c in ALL_CNAMES {
            let src = render_isin(ISIN_ENTRY, c).unwrap();
            assert!(src.contains(&is_nan_code(c)), "missing sort is_nan builder for {c}");
            assert!(src.contains(&ascending_value_cmp_code(c)), "missing sort cmp3 builder for {c}");
            assert!(src.contains(&render_search_bound_code(c)), "missing search bound builder for {c}");
            assert!(src.contains(&format!("__device__ bool {SORT_IS_NAN_FN}({c} a)")));
            assert!(src.contains(&format!("__device__ int {SORT_CMP3_FN}({c} a, {c} b)")));
            assert!(src.contains(&format!("__device__ rstsr_usz {SEARCH_BOUND_FN}(")));
        }
    }

    /// The kernel is a lower-bound membership test: NaN guard before the bound, `side_right=0`,
    /// no sorter, equality through `rstsr_sort_cmp3(..., key) == 0`, final XOR with `invert`, and
    /// the `m == 0` branch before any `x1` read.
    #[test]
    fn rendered_source_is_complete_and_ordered() {
        let mut sources = Vec::new();
        for c in ALL_CNAMES {
            let src = render_isin(ISIN_ENTRY, c).unwrap();
            assert!(src.contains(&format!("extern \"C\" __global__ void {ISIN_ENTRY}(")), "entry for {c}");
            assert!(src.contains("bool* __restrict__ out"));
            assert!(src.contains(&format!("const {c}* __restrict__ x1")));
            assert!(src.contains("int x1_rank"));
            assert!(src.contains("const rstsr_usz* __restrict__ x1_shape"));
            assert!(src.contains("const rstsr_usz* __restrict__ x1_strides"));
            assert!(src.contains("rstsr_usz x1_off"));
            assert!(src.contains(&format!("const {c}* __restrict__ sorted")));
            assert!(src.contains("rstsr_usz m"));
            assert!(src.contains("rstsr_usz n1"));
            assert!(src.contains("int invert"));
            assert!(src.contains("int col_major"));
            assert!(src.contains("const rstsr_usz step = (rstsr_usz)gridDim.x * (rstsr_usz)blockDim.x;"));
            assert!(src.contains("lin < n1; lin += step"));
            assert!(src.contains("if (m == 0)"));
            assert!(src.contains("out[lin] = (bool)(invert != 0);"));
            assert!(src.contains("continue;"));
            assert!(src.contains("rstsr_iter_offset(lin, x1_rank, x1_shape, x1_strides, x1_off, col_major)"));
            assert!(src.contains(&format!("if ({SORT_IS_NAN_FN}(key))")));
            assert!(src.contains(&format!(
                "{SEARCH_BOUND_FN}(sorted, (rstsr_usz)0, (rstsr_isz)1, (const rstsr_usz*)0, m, key, 0)"
            )));
            assert!(src.contains("const bool in_range = (pos < m);"));
            assert!(src.contains("const rstsr_usz check_pos = in_range ? pos : (rstsr_usz)0;"));
            assert!(src.contains(&format!("const bool eq = ({SORT_CMP3_FN}(sorted[check_pos], key) == 0);")));
            assert!(src.contains("const bool found = in_range && eq;"));
            assert!(src.contains("out[lin] = (bool)(found ^ (invert != 0));"));

            // The m==0 branch is the first operation in the loop body and precedes every x1
            // access and every bound call.
            let loop_pos = src.find("for (rstsr_usz lin").expect("loop");
            let m0_pos = src[loop_pos..].find("if (m == 0)").expect("m==0 branch") + loop_pos;
            let off_pos = src.find("rstsr_iter_offset(lin").expect("x1 addressing");
            let nan_pos = src.find(&format!("if ({SORT_IS_NAN_FN}(key))")).expect("NaN guard");
            let bound_pos = src.find(&format!("{SEARCH_BOUND_FN}(sorted")).expect("bound call");
            let eq_pos = src.find(&format!("{SORT_CMP3_FN}(sorted[check_pos]")).expect("equality");
            let found_pos = src.find("const bool found = in_range && eq;").expect("found");
            assert!(m0_pos < off_pos, "m==0 branch must precede x1 addressing for {c}");
            assert!(off_pos < nan_pos && nan_pos < bound_pos, "guard order for {c}");
            assert!(bound_pos < eq_pos && eq_pos < found_pos, "equality before range test for {c}");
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
                "sort_launch",
                "dedup",
                "hash",
                "cfg(",
            ] {
                assert!(!src.to_lowercase().contains(forbidden), "forbidden token {forbidden} in {c} source");
            }
            sources.push(src);
        }
        let unique: std::collections::BTreeSet<&str> = sources.iter().map(|s| s.as_str()).collect();
        assert_eq!(unique.len(), ALL_CNAMES.len(), "every C name class must have a distinct source");

        // Class-specific comparator blocks are spliced verbatim from the sort builders.
        for c in INT_CNAMES {
            let src = render_isin(ISIN_ENTRY, c).unwrap();
            assert!(src.contains("(void)a;"));
            assert!(src.contains("return false;"));
        }
        for c in FLOAT_CNAMES {
            assert!(render_isin(ISIN_ENTRY, c).unwrap().contains("isnan(a) || isnan(b)"));
        }
        for (c, promote) in HALF_CNAMES {
            let src = render_isin(ISIN_ENTRY, c).unwrap();
            assert!(src.contains(&format!("const float fa = {promote}(a);")));
            assert!(src.contains(&format!("return isnan({promote}(a));")));
        }
        for (c, real) in COMPLEX_CNAMES {
            let src = render_isin(ISIN_ENTRY, c).unwrap();
            assert!(src.contains(&format!("const {real} ar = a.re, ai = a.im, br = b.re, bi = b.im;")));
            assert!(src.contains("if (ar < br)"));
            assert!(src.contains("if (ai < bi || (isnan(bi) && !isnan(ai)))"));
        }
    }

    #[test]
    fn entry_symbol_is_fixed_and_aliases_render_identically() {
        let err = render_isin("rstsr_isin_other", "double").unwrap_err();
        assert!(format!("{:?}", err.inner).contains("entry symbol must be rstsr_isin"));

        assert_eq!(<i64 as CudaDType>::CNAME, <isize as CudaDType>::CNAME);
        assert_eq!(<u64 as CudaDType>::CNAME, <usize as CudaDType>::CNAME);
        assert_eq!(
            render_isin(ISIN_ENTRY, <i64 as CudaDType>::CNAME).unwrap(),
            render_isin(ISIN_ENTRY, <isize as CudaDType>::CNAME).unwrap()
        );
        assert_eq!(
            render_isin(ISIN_ENTRY, <u64 as CudaDType>::CNAME).unwrap(),
            render_isin(ISIN_ENTRY, <usize as CudaDType>::CNAME).unwrap()
        );
        assert_ne!(
            render_isin(ISIN_ENTRY, <f16 as CudaDType>::CNAME).unwrap(),
            render_isin(ISIN_ENTRY, <bf16 as CudaDType>::CNAME).unwrap()
        );
        assert_ne!(
            render_isin(ISIN_ENTRY, <Complex<f32> as CudaDType>::CNAME).unwrap(),
            render_isin(ISIN_ENTRY, <Complex<f64> as CudaDType>::CNAME).unwrap()
        );
    }

    /// Assembled source keeps the shared index helper and dtype includes and contains no
    /// unsubstituted token.
    #[test]
    fn assembled_source_splices_helpers_and_includes() {
        for (c, includes) in
            [("__half", <f16 as CudaDType>::INCLUDES), ("__nv_bfloat16", <bf16 as CudaDType>::INCLUDES)]
        {
            let src = crate::kernel::assemble_source(includes, &render_isin(ISIN_ENTRY, c).unwrap());
            assert!(src.contains("rstsr_iter_offset("), "{c}");
            assert!(src.contains("rstsr_search_bound("), "{c}");
            assert!(src.contains("rstsr_sort_cmp3("), "{c}");
            assert!(src.contains("rstsr_sort_is_nan("), "{c}");
            assert!(!src.contains('@'), "unsubstituted token for {c}");
        }
        let c32 = crate::kernel::assemble_source(
            <Complex<f32> as CudaDType>::INCLUDES,
            &render_isin(ISIN_ENTRY, <Complex<f32> as CudaDType>::CNAME).unwrap(),
        );
        assert!(c32.contains("rstsr_c32"));
        assert!(!c32.contains('@'));
    }

    #[test]
    fn grid_geometry_is_bounded_and_grid_strides() {
        assert_eq!(ISIN_BLOCK, 256);
        assert_eq!(ISIN_MAX_BLOCKS, 4096);
        assert_eq!(isin_grid_blocks(0), 0);
        assert_eq!(isin_grid_blocks(1), 1);
        assert_eq!(isin_grid_blocks(256), 1);
        assert_eq!(isin_grid_blocks(257), 2);
        assert_eq!(isin_grid_blocks(1024), 4);
        assert_eq!(isin_grid_blocks(1025), 5);
        assert_eq!(isin_grid_blocks(4096 * 256), 4096);
        assert_eq!(isin_grid_blocks(4096 * 256 + 1), 4096);
        assert_eq!(isin_grid_blocks(1_048_577), 4096);
        assert_eq!(isin_grid_blocks(usize::MAX), 4096);
        assert!(isin_grid_blocks(usize::MAX) <= u32::MAX as usize);
    }
}
