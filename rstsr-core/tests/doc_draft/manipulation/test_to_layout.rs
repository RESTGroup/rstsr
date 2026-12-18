use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_to_layout {
    use super::*;
    static FUNC: &str = "doc_to_layout";

    #[test]
    fn test_doc_basic() {
        // Basic usage of to_layout
        crate::specify_test!("test_doc_basic");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // Convert tensor to a different layout
        let a = rt::arange((12, &device)).into_shape([3, 4]);
        println!("a layout: {:?}", a.layout());
        // 2-Dim (dyn), contiguous: Cc
        // shape: [3, 4], stride: [4, 1], offset: 0
        assert_eq!(
            format!("{:?}", a.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [3, 4], stride: [4, 1], offset: 0"
        );

        // Convert to F-contiguous layout
        let layout_f = [3, 4].f();
        let b = a.to_layout(layout_f);
        println!("b layout: {:?}", b.layout());
        // 2-Dim, contiguous: Ff
        // shape: [3, 4], stride: [1, 3], offset: 0
        assert_eq!(format!("{:?}", b.layout()), "2-Dim, contiguous: Ff\nshape: [3, 4], stride: [1, 3], offset: 0");
        assert!(b.f_contig());
        assert_eq!(b.shape(), &[3, 4]);

        // Values are preserved
        assert!(rt::allclose(&a, &b, None));
    }

    #[test]
    fn test_doc_reshape_via_layout() {
        // Using to_layout to reshape tensor
        crate::specify_test!("test_doc_reshape_via_layout");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((12, &device)).into_shape([3, 4]);
        println!("a shape: {:?}", a.shape());
        // a shape: [3, 4]
        assert_eq!(format!("a shape: {:?}", a.shape()), "a shape: [3, 4]");

        // Flatten to 1D
        let layout_1d = [12].c();
        let b = a.to_layout(layout_1d);
        println!("b shape: {:?}", b.shape());
        // b shape: [12]
        assert_eq!(b.shape(), &[12]);
        assert_eq!(format!("b shape: {:?}", b.shape()), "b shape: [12]");
        // Displayed flattening example: row-major element order is kept
        println!("{b}");
        // [ 0 1 2 ... 9 10 11]
        assert_eq!(format!("{b}"), "[ 0 1 2 ... 9 10 11]");
        let b_expected = rt::arange((12, &device));
        assert!(rt::allclose(&b, &b_expected, None));

        // Reshape to different 2D
        let layout_2d = [2, 6].c();
        let c = b.to_layout(layout_2d);
        println!("c shape: {:?}", c.shape());
        // c shape: [2, 6]
        assert_eq!(c.shape(), &[2, 6]);
        assert_eq!(format!("c shape: {:?}", c.shape()), "c shape: [2, 6]");
        let c_expected = rt::arange((12, &device)).into_shape([2, 6]);
        assert!(rt::allclose(&c, &c_expected, None));
    }

    #[test]
    fn test_doc_order_difference() {
        // Shape-changing to_layout follows the device default order
        crate::specify_test!("test_doc_order_difference");

        let mut row_device = TESTCFG.device.clone();
        row_device.set_default_order(RowMajor);
        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);

        let a_row = rt::arange((12, &row_device)).into_shape([3, 4]);
        let a_col = rt::arange((12, &col_device)).into_shape([3, 4]);
        let b_row = a_row.to_layout([2, 6].c());
        let b_col = a_col.to_layout([2, 6].c());
        println!("{b_row}");
        println!("{b_col}");
        let row_out = format!("{b_row}");
        let col_out = format!("{b_col}");

        // [[ 0 1 2 3 4 5]
        //  [ 6 7 8 9 10 11]]
        assert_eq!(row_out, "[[ 0 1 2 3 4 5]\n [ 6 7 8 9 10 11]]");
        // [[ 0 2 4 6 8 10]
        //  [ 1 3 5 7 9 11]]
        assert_eq!(col_out, "[[ 0 2 4 6 8 10]\n [ 1 3 5 7 9 11]]");
        assert_eq!(b_row.shape(), &[2, 6]);
        assert_eq!(b_col.shape(), &[2, 6]);
    }

    #[test]
    fn test_doc_flatten_same_sequence() {
        // For the 1-D `[12].c()` target both default orders print the same values:
        // the ColMajor `into_shape` input is F-contiguous with the 0..11 memory sequence.
        crate::specify_test!("test_doc_flatten_same_sequence");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((12, &device)).into_shape([3, 4]);
        let b = a.to_layout([12].c());
        println!("{b}");
        let row_out = format!("{b}");
        // [ 0 1 2 ... 9 10 11]

        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);

        let a = rt::arange((12, &col_device)).into_shape([3, 4]);
        let b = a.to_layout([12].c());
        println!("{b}");
        let col_out = format!("{b}");
        // [ 0 1 2 ... 9 10 11]

        assert_eq!(row_out, "[ 0 1 2 ... 9 10 11]");
        assert_eq!(col_out, "[ 0 1 2 ... 9 10 11]");
    }

    #[test]
    fn test_doc_c_layout_flatten_col_major() {
        // A C-layout input flattened under a ColMajor device reads in column-major order
        crate::specify_test!("test_doc_c_layout_flatten_col_major");

        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &col_device);
        let b = a.to_layout([6].c());
        println!("{b}");
        // [ 0 3 1 4 2 5]
        assert_eq!(format!("{b}"), "[ 0 3 1 4 2 5]");
        assert_eq!(b.shape(), &[6]);
    }

    #[test]
    fn test_doc_custom_layout() {
        // Using custom layout with specific strides (transpose effect)
        crate::specify_test!("test_doc_custom_layout");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        println!("{a}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        assert_eq!(format!("{a}"), "[[ 0 1 2]\n [ 3 4 5]]");

        // Create F-contiguous layout which effectively transposes the data
        let layout_f = [2, 3].f();
        let b = a.to_layout(layout_f);
        println!("{b}");
        // F-contiguous layout reorders the data
        assert_eq!(b.shape(), &[2, 3]);

        // For a custom transposed view, use transpose instead
        let c = a.t();
        println!("{c}");
        // [[ 0 3]
        //  [ 1 4]
        //  [ 2 5]]
        assert_eq!(c.shape(), &[3, 2]);
        assert_eq!(format!("{c}"), "[[ 0 3]\n [ 1 4]\n [ 2 5]]");

        let expected = rt::tensor_from_nested!([[0, 3], [1, 4], [2, 5]], &device);
        assert!(rt::allclose(&c, &expected, None));
    }
}
