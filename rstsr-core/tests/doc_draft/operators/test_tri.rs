//! doc_draft for the triangular pack/unpack functions: the `pack_tri` and
//! `unpack_tri` docstring examples, including the `_with_output` forms
//! (behavioral `uplo`/`symm` cases live in `core_func::operators::test_tri`).

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_tri {
    use super::*;
    static FUNC: &str = "doc_tri";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // pack_tri: pack the lower triangle into a length-6 vector, entries
        // visited in the device default order
        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);
        println!("{}", rt::pack_tri(&a, FlagUpLo::L));
        // [ 1 4 5 7 8 9]
        assert_eq!(format!("{}", rt::pack_tri(&a, FlagUpLo::L)), "[ 1 4 5 7 8 9]");

        // pack_tri elaborated: for rank >= 3 the packed axis goes to the back
        // under RowMajor ...
        let b = rt::tensor_from_nested!([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], &device);
        println!("{:?}", rt::pack_tril(&b).shape());
        // [2, 3]
        assert_eq!(rt::pack_tril(&b).shape(), &[2, 3]);

        // ... and to the front under ColMajor (the same logical tensor)
        device.set_default_order(ColMajor);
        let b = rt::tensor_from_nested!([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], &device);
        println!("{:?}", rt::pack_tril(&b).shape());
        // [3, 2]
        assert_eq!(rt::pack_tril(&b).shape(), &[3, 2]);
        device.set_default_order(RowMajor);

        // unpack_tri (Sy): restore a symmetric matrix
        let packed = rt::tensor_from_nested!([1.0, 4.0, 5.0, 7.0, 8.0, 9.0], &device);
        println!("{}", rt::unpack_tri(&packed, FlagUpLo::L, FlagSymm::Sy));
        // [[ 1 4 7]
        //  [ 4 5 8]
        //  [ 7 8 9]]
        assert_eq!(
            format!("{}", rt::unpack_tri(&packed, FlagUpLo::L, FlagSymm::Sy)),
            "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]"
        );

        // unpack_tri (N): no symmetry assumed, the opposite triangle is zero-filled
        println!("{}", rt::unpack_tri(&packed, FlagUpLo::L, FlagSymm::N));
        // [[ 1 0 0]
        //  [ 4 5 0]
        //  [ 7 8 9]]
        assert_eq!(
            format!("{}", rt::unpack_tri(&packed, FlagUpLo::L, FlagSymm::N)),
            "[[ 1 0 0]\n [ 4 5 0]\n [ 7 8 9]]"
        );

        // pack_tri_with_output: the same packed vector, written into a
        // caller-provided output
        let mut packed_out: Tensor<f64, _> = rt::zeros(([6], &device));
        rt::pack_tri_with_output(&a, FlagUpLo::L, &mut packed_out);
        println!("{packed_out}");
        // [ 1 4 5 7 8 9]
        assert_eq!(format!("{packed_out}"), "[ 1 4 5 7 8 9]");

        // unpack_tri_with_output: the same symmetric restore, written into a
        // caller-provided output
        let mut unpacked_out: Tensor<f64, _> = rt::zeros(([3, 3], &device));
        rt::unpack_tri_with_output(&packed, FlagUpLo::L, FlagSymm::Sy, &mut unpacked_out);
        println!("{unpacked_out}");
        // [[ 1 4 7]
        //  [ 4 5 8]
        //  [ 7 8 9]]
        assert_eq!(format!("{unpacked_out}"), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");
    }

    #[test]
    fn test_doc_unpack_orders() {
        crate::specify_test!("test_doc_unpack_orders");
        let mut device = TESTCFG.device.clone();

        // RowMajor: pack the lower triangle, then unpack it back into a
        // symmetric matrix
        device.set_default_order(RowMajor);
        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);
        let packed = rt::pack_tri(&a, FlagUpLo::L);
        println!("{packed}");
        // [ 1 4 5 7 8 9]
        let restored = rt::unpack_tri(&packed, FlagUpLo::L, FlagSymm::Sy);
        println!("{restored}");
        // [[ 1 4 7]
        //  [ 4 5 8]
        //  [ 7 8 9]]
        println!("{:?}", restored.layout());
        // 2-Dim (dyn), contiguous: Cc
        // shape: [3, 3], stride: [3, 1], offset: 0
        assert_eq!(format!("{packed}"), "[ 1 4 5 7 8 9]");
        assert_eq!(format!("{restored}"), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");
        assert_eq!(
            format!("{:?}", restored.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [3, 3], stride: [3, 1], offset: 0"
        );

        // ColMajor: rebuild the same logical matrix; the packed entries are
        // visited in the device order and the restored matrix is F-contiguous
        device.set_default_order(ColMajor);
        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);
        let packed = rt::pack_tri(&a, FlagUpLo::L);
        println!("{packed}");
        // [ 1 4 7 5 8 9]
        let restored = rt::unpack_tri(&packed, FlagUpLo::L, FlagSymm::Sy);
        println!("{restored}");
        // [[ 1 4 7]
        //  [ 4 5 8]
        //  [ 7 8 9]]
        println!("{:?}", restored.layout());
        // 2-Dim (dyn), contiguous: Ff
        // shape: [3, 3], stride: [1, 3], offset: 0
        assert_eq!(format!("{packed}"), "[ 1 4 7 5 8 9]");
        assert_eq!(format!("{restored}"), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");
        assert_eq!(
            format!("{:?}", restored.layout()),
            "2-Dim (dyn), contiguous: Ff\nshape: [3, 3], stride: [1, 3], offset: 0"
        );

        // the same 1-D packed vector is read in each order's own entry order,
        // so unpacking the row-major vector under ColMajor restores a different matrix
        let packed_row_major = rt::tensor_from_nested!([1.0, 4.0, 5.0, 7.0, 8.0, 9.0], &device);
        println!("{}", rt::unpack_tri(&packed_row_major, FlagUpLo::L, FlagSymm::Sy));
        // [[ 1 4 5]
        //  [ 4 7 8]
        //  [ 5 8 9]]
        assert_eq!(
            format!("{}", rt::unpack_tri(&packed_row_major, FlagUpLo::L, FlagSymm::Sy)),
            "[[ 1 4 5]\n [ 4 7 8]\n [ 5 8 9]]"
        );
    }

    #[test]
    fn test_doc_pack_with_output_orders() {
        crate::specify_test!("test_doc_pack_with_output_orders");
        let mut device = TESTCFG.device.clone();

        // RowMajor: the lower-triangle entries are visited row by row
        device.set_default_order(RowMajor);
        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);
        let mut out: Tensor<f64, _> = rt::zeros(([6], &device));
        rt::pack_tri_with_output(&a, FlagUpLo::L, &mut out);
        println!("{out}");
        // [ 1 4 5 7 8 9]
        assert_eq!(format!("{out}"), "[ 1 4 5 7 8 9]");

        // ColMajor: rebuild the same logical input; entries are visited column by column
        device.set_default_order(ColMajor);
        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);
        let mut out: Tensor<f64, _> = rt::zeros(([6], &device));
        rt::pack_tri_with_output(&a, FlagUpLo::L, &mut out);
        println!("{out}");
        // [ 1 4 7 5 8 9]
        assert_eq!(format!("{out}"), "[ 1 4 7 5 8 9]");
    }

    #[test]
    fn test_doc_unpack_with_output_orders() {
        crate::specify_test!("test_doc_unpack_with_output_orders");
        let mut device = TESTCFG.device.clone();

        // RowMajor: the raw packed vector is read in row-major triangle order
        device.set_default_order(RowMajor);
        let packed = rt::tensor_from_nested!([1.0, 4.0, 5.0, 7.0, 8.0, 9.0], &device);
        let mut out: Tensor<f64, _> = rt::zeros(([3, 3], &device));
        rt::unpack_tri_with_output(&packed, FlagUpLo::L, FlagSymm::Sy, &mut out);
        println!("{out}");
        // [[ 1 4 7]
        //  [ 4 5 8]
        //  [ 7 8 9]]
        println!("{:?}", out.layout());
        // 2-Dim (dyn), contiguous: Cc
        // shape: [3, 3], stride: [3, 1], offset: 0
        assert_eq!(format!("{out}"), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");
        assert_eq!(
            format!("{:?}", out.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [3, 3], stride: [3, 1], offset: 0"
        );

        // ColMajor: the same raw packed vector is read in column-major triangle order,
        // and the preallocated output follows the column-major device order
        device.set_default_order(ColMajor);
        let packed = rt::tensor_from_nested!([1.0, 4.0, 5.0, 7.0, 8.0, 9.0], &device);
        let mut out: Tensor<f64, _> = rt::zeros(([3, 3], &device));
        rt::unpack_tri_with_output(&packed, FlagUpLo::L, FlagSymm::Sy, &mut out);
        println!("{out}");
        // [[ 1 4 5]
        //  [ 4 7 8]
        //  [ 5 8 9]]
        println!("{:?}", out.layout());
        // 2-Dim (dyn), contiguous: Ff
        // shape: [3, 3], stride: [1, 3], offset: 0
        assert_eq!(format!("{out}"), "[[ 1 4 5]\n [ 4 7 8]\n [ 5 8 9]]");
        assert_eq!(
            format!("{:?}", out.layout()),
            "2-Dim (dyn), contiguous: Ff\nshape: [3, 3], stride: [1, 3], offset: 0"
        );
    }
}
