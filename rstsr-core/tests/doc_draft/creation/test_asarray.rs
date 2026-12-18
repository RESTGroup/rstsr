//! Doc-draft twins of the `asarray` docstrings.
//!
//! Every displayed line is pasted from the actual run and pinned by string
//! assertions.

use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

mod doc_asarray {
    use super::*;
    static FUNC: &str = "doc_asarray";

    #[test]
    fn vec_shape_device() {
        crate::specify_test!("vec_shape_device");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // vector as input, row-major layout by default
        let input = vec![1, 2, 3, 4, 5, 6];
        let a = rt::asarray((input, [2, 3], &device));
        println!("{a}");
        // [[ 1 2 3]
        //  [ 4 5 6]]
        assert_eq!(format!("{a}"), "[[ 1 2 3]\n [ 4 5 6]]");
        println!("{:?}", a.layout());
        // 2-Dim (dyn), contiguous: Cc
        // shape: [2, 3], stride: [3, 1], offset: 0
        assert_eq!(
            format!("{:?}", a.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 3], stride: [3, 1], offset: 0"
        );
        assert!(rt::allclose(&a, &rt::tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device), None));
    }

    #[test]
    fn vec_layout_f() {
        crate::specify_test!("vec_layout_f");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // vector as input, explicit column-major layout
        let a = rt::asarray((vec![1, 2, 3, 4, 5, 6], [2, 3].f(), &device));
        println!("{a}");
        // [[ 1 3 5]
        //  [ 2 4 6]]
        assert_eq!(format!("{a}"), "[[ 1 3 5]\n [ 2 4 6]]");
        println!("{:?}", a.layout());
        // 2-Dim (dyn), contiguous: Ff
        // shape: [2, 3], stride: [1, 2], offset: 0
        assert_eq!(
            format!("{:?}", a.layout()),
            "2-Dim (dyn), contiguous: Ff\nshape: [2, 3], stride: [1, 2], offset: 0"
        );
        assert!(rt::allclose(&a, &rt::tensor_from_nested!([[1, 3, 5], [2, 4, 6]], &device), None));
    }

    #[test]
    fn vec_shape_col_default() {
        crate::specify_test!("vec_shape_col_default");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // vector as input, shape follows the device's column-major default
        device.set_default_order(ColMajor);
        let a = rt::asarray((vec![1, 2, 3, 4, 5, 6], [2, 3], &device));
        println!("{a}");
        // [[ 1 3 5]
        //  [ 2 4 6]]
        assert_eq!(format!("{a}"), "[[ 1 3 5]\n [ 2 4 6]]");
        println!("{:?}", a.layout());
        // 2-Dim (dyn), contiguous: Ff
        // shape: [2, 3], stride: [1, 2], offset: 0
        assert_eq!(
            format!("{:?}", a.layout()),
            "2-Dim (dyn), contiguous: Ff\nshape: [2, 3], stride: [1, 2], offset: 0"
        );
        assert!(rt::allclose(&a, &rt::tensor_from_nested!([[1, 3, 5], [2, 4, 6]], &device), None));
    }

    #[test]
    fn vec_bare() {
        crate::specify_test!("vec_bare");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // bare vector: default CPU device, 1-D
        let a = rt::asarray(vec![1, 2, 3, 4, 5, 6]);
        println!("{a}");
        // [ 1 2 3 4 5 6]
        assert_eq!(format!("{a}"), "[ 1 2 3 4 5 6]");
        println!("{:?}", a.layout());
        // 1-Dim (dyn), contiguous: CcFf
        // shape: [6], stride: [1], offset: 0
        assert_eq!(format!("{:?}", a.layout()), "1-Dim (dyn), contiguous: CcFf\nshape: [6], stride: [1], offset: 0");
        assert!(rt::allclose(&a, &rt::tensor_from_nested!([1, 2, 3, 4, 5, 6], &device), None));
    }

    #[test]
    fn slice_layout() {
        crate::specify_test!("slice_layout");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // immutable slice as input: a tensor view over the caller's data
        let input = &[1, 2, 3, 4, 5, 6];
        let a = rt::asarray((input.as_ref(), [2, 3].c(), &device));
        println!("{a}");
        // [[ 1 2 3]
        //  [ 4 5 6]]
        assert_eq!(format!("{a}"), "[[ 1 2 3]\n [ 4 5 6]]");
        println!("{:?}", a.layout());
        // 2-Dim (dyn), contiguous: Cc
        // shape: [2, 3], stride: [3, 1], offset: 0
        assert_eq!(
            format!("{:?}", a.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 3], stride: [3, 1], offset: 0"
        );
        assert!(rt::allclose(&a, &rt::tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device), None));
    }

    #[test]
    fn mut_slice() {
        crate::specify_test!("mut_slice");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // mutable slice as input: write through the tensor view
        let mut input = vec![1, 2, 3, 4, 5, 6];
        let mut a = rt::asarray((&mut input, [2, 3].c(), &device));
        a[[0, 0]] = 10;
        println!("{a:2}");
        // [[ 10  2  3]
        //  [  4  5  6]]
        assert_eq!(format!("{a:2}"), "[[ 10  2  3]\n [  4  5  6]]");
        println!("{input:?}");
        // [10, 2, 3, 4, 5, 6]
        assert_eq!(format!("{input:?}"), "[10, 2, 3, 4, 5, 6]");
        assert_eq!(input, vec![10, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn subview_layout() {
        crate::specify_test!("subview_layout");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // sub-view of a vector via an explicit layout
        let input = (0..30).collect::<Vec<i32>>();
        let layout = Layout::new([3, 2], [2, 7], 5).unwrap();
        let a = rt::asarray((&input, layout, &device));
        println!("{a:2}");
        // [[  5 12]
        //  [  7 14]
        //  [  9 16]]
        assert_eq!(format!("{a:2}"), "[[  5 12]\n [  7 14]\n [  9 16]]");
        assert!(rt::allclose(&a, &rt::tensor_from_nested!([[5, 12], [7, 14], [9, 16]], &device), None));
    }

    #[test]
    fn scalar() {
        crate::specify_test!("scalar");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // scalar as input: zero-dimensional tensor
        let a: Tensor<i32, _> = rt::asarray((42, &device));
        println!("{a}");
        // 42
        assert_eq!(format!("{a}"), "42");
        println!("{:?}", a.layout());
        // 0-Dim (dyn), contiguous: CcFf
        // shape: [], stride: [], offset: 0
        assert_eq!(format!("{:?}", a.layout()), "0-Dim (dyn), contiguous: CcFf\nshape: [], stride: [], offset: 0");
        assert_eq!(a.shape(), &[] as &[usize]);
    }

    #[test]
    fn fallible() {
        crate::specify_test!("fallible");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // shape [2, 3] needs six elements, but only three are supplied
        assert!(rt::asarray_f((vec![1, 2, 3], [2, 3], &device)).is_err());
    }
}

mod doc_asarray_from_tensor {
    use super::*;
    static FUNC: &str = "doc_asarray_from_tensor";

    #[test]
    fn tensor_order() {
        crate::specify_test!("tensor_order");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // generate a strided, non-row-or-col-prefer tensor view
        let a_raw = rt::arange((96, &device)).into_shape([4, 6, 4]);
        let a = a_raw.i((..2, slice!(2, 6, 2), 2..)).into_transpose([1, 0, 2]);
        println!("{a}");
        // [[[ 10 11]
        //   [ 34 35]]
        //
        //  [[ 18 19]
        //   [ 42 43]]]
        assert_eq!(format!("{a}"), "[[[ 10 11]\n  [ 34 35]]\n\n [[ 18 19]\n  [ 42 43]]]");
        println!("{:?}", a.layout());
        // 3-Dim (dyn), contiguous: Custom
        // shape: [2, 2, 2], stride: [8, 24, 1], offset: 10
        assert_eq!(
            format!("{:?}", a.layout()),
            "3-Dim (dyn), contiguous: Custom\nshape: [2, 2, 2], stride: [8, 24, 1], offset: 10"
        );
        let expected = rt::tensor_from_nested!([[[10, 11], [34, 35]], [[18, 19], [42, 43]]], &device);
        assert!(rt::allclose(&a, &expected, None));

        // K: keep the original axis order as much as possible
        let b = rt::asarray((&a, TensorIterOrder::K));
        println!("{b}");
        // [[[ 10 11]
        //   [ 34 35]]
        //
        //  [[ 18 19]
        //   [ 42 43]]]
        assert_eq!(format!("{b}"), "[[[ 10 11]\n  [ 34 35]]\n\n [[ 18 19]\n  [ 42 43]]]");
        println!("{:?}", b.layout());
        // 3-Dim (dyn), contiguous: Custom
        // shape: [2, 2, 2], stride: [2, 4, 1], offset: 0
        assert_eq!(
            format!("{:?}", b.layout()),
            "3-Dim (dyn), contiguous: Custom\nshape: [2, 2, 2], stride: [2, 4, 1], offset: 0"
        );
        assert_eq!(b.stride(), &[2, 4, 1]);
        assert!(rt::allclose(&b, &expected, None));

        // C: row-major layout
        let b = rt::asarray((&a, TensorIterOrder::C));
        println!("{b}");
        // [[[ 10 11]
        //   [ 34 35]]
        //
        //  [[ 18 19]
        //   [ 42 43]]]
        assert_eq!(format!("{b}"), "[[[ 10 11]\n  [ 34 35]]\n\n [[ 18 19]\n  [ 42 43]]]");
        println!("{:?}", b.layout());
        // 3-Dim (dyn), contiguous: Cc
        // shape: [2, 2, 2], stride: [4, 2, 1], offset: 0
        assert_eq!(
            format!("{:?}", b.layout()),
            "3-Dim (dyn), contiguous: Cc\nshape: [2, 2, 2], stride: [4, 2, 1], offset: 0"
        );
        assert_eq!(b.stride(), &[4, 2, 1]);
        assert!(rt::allclose(&b, &expected, None));

        // F: column-major layout
        let b = rt::asarray((&a, TensorIterOrder::F));
        println!("{b}");
        // [[[ 10 11]
        //   [ 34 35]]
        //
        //  [[ 18 19]
        //   [ 42 43]]]
        assert_eq!(format!("{b}"), "[[[ 10 11]\n  [ 34 35]]\n\n [[ 18 19]\n  [ 42 43]]]");
        println!("{:?}", b.layout());
        // 3-Dim (dyn), contiguous: Ff
        // shape: [2, 2, 2], stride: [1, 2, 4], offset: 0
        assert_eq!(
            format!("{:?}", b.layout()),
            "3-Dim (dyn), contiguous: Ff\nshape: [2, 2, 2], stride: [1, 2, 4], offset: 0"
        );
        assert_eq!(b.stride(), &[1, 2, 4]);
        assert!(rt::allclose(&b, &expected, None));

        // tensor input preserves dtype and dimensionality
        let a_copy: Tensor<i32, _, IxD> = rt::asarray(&a);
        assert_eq!(a_copy.shape(), a.shape());
        assert!(rt::allclose(&a_copy, &expected, None));
    }
}
