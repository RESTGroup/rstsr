#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_reshape {
    use super::*;
    static FUNC: &str = "doc_reshape";

    #[test]
    fn quick_start() {
        crate::specify_test!("quick_start");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device));
        let result = a.reshape([2, 3]);
        println!("{result}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        let target = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        assert!(rt::allclose(&result, &target, None));

        // in this case, unspecified axes length is inferred as 6 / 3 = 2
        let a = rt::arange((6, &device));
        let result = a.reshape([3, -1]);
        println!("{result}");
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        let target = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &device);
        assert!(rt::allclose(&result, &target, None));
    }

    #[test]
    fn elaborated_diff_row_col() {
        crate::specify_test!("elaborated_diff_row_col");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let b = a.reshape([3, 2]);
        let a_vec = a.view().iter().collect::<Vec<_>>();
        let b_vec = b.view().iter().collect::<Vec<_>>();
        // iterated sequence is the same
        assert_eq!(a_vec, b_vec);

        let mut device = DeviceCpu::default();
        device.set_default_order(ColMajor);
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let b = a.reshape([3, 2]);
        let a_c_vec = a.view().iter().collect::<Vec<_>>();
        let b_c_vec = b.view().iter().collect::<Vec<_>>();
        // iterated sequence is the same
        assert_eq!(a_c_vec, b_c_vec);
        // iterated sequence is different from row-major
        assert_ne!(a_c_vec, a_vec);

        // Row-major reshape
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        // a: [[0, 1, 2], [3, 4, 5]]
        // b: [[0, 1], [2, 3], [4, 5]]
        // iterated sequence: [0, 1, 2, 3, 4, 5]

        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        println!("{a}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        let b = a.reshape([3, 2]);
        println!("{b}");
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        let b_expected = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &device);
        assert!(rt::allclose(&b, &b_expected, None));

        let a_vec = a.view().iter().cloned().collect::<Vec<_>>();
        println!("{a_vec:?}");
        // [0, 1, 2, 3, 4, 5]
        let b_vec = b.view().iter().cloned().collect::<Vec<_>>();
        println!("{b_vec:?}");
        // [0, 1, 2, 3, 4, 5]
        // iterated sequence is the same
        assert_eq!(a_vec, b_vec);
        assert_eq!(a_vec, vec![0, 1, 2, 3, 4, 5]);

        // Column-major reshape
        let mut device = DeviceCpu::default();
        device.set_default_order(ColMajor);
        // a: [[0, 1, 2], [3, 4, 5]]
        // b: [[0, 4], [3, 2], [1, 5]]
        // iterated sequence: [0, 3, 1, 4, 2, 5]

        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        println!("{a}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        let b = a.reshape([3, 2]);
        println!("{b}");
        // [[ 0 4]
        //  [ 3 2]
        //  [ 1 5]]
        let b_expected = rt::tensor_from_nested!([[0, 4], [3, 2], [1, 5]], &device);
        assert!(rt::allclose(&b, &b_expected, None));

        let a_vec = a.view().iter().cloned().collect::<Vec<_>>();
        println!("{a_vec:?}");
        // [0, 3, 1, 4, 2, 5]
        let b_vec = b.view().iter().cloned().collect::<Vec<_>>();
        println!("{b_vec:?}");
        // [0, 3, 1, 4, 2, 5]
        // iterated sequence is the same
        assert_eq!(a_vec, b_vec);
        assert_eq!(a_vec, vec![0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn elaborated_clone_occasion() {
        crate::specify_test!("elaborated_clone_occasion");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // some strided tensor
        // contiguous situation: (4, [6, 9]), or say the last two dimensions are contiguous
        let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
        println!("{:?}", a.layout());
        // 3-Dim (dyn), contiguous: c
        // shape: [4, 6, 9], stride: [72, 9, 1], offset: 0
        assert_eq!(a.shape(), &[4, 6, 9]);
        assert_eq!(a.stride(), &[72, 9, 1]);
        assert!(!a.c_contig());

        // reshape that does not require clone (outputs tensor view)

        // split a single dimension into multiple dimensions
        // (4, 6, 9) -> ([2, 2], 6, 9)
        assert!(!a.reshape([2, 2, 6, 9]).is_owned());
        // (4, 6, 9) -> (4, [3, 2], 9)
        assert!(!a.reshape([4, 3, 2, 9]).is_owned());
        // (4, 6, 9) -> (4, [2, 3], [3, 3])
        assert!(!a.reshape([4, 2, 3, 3, 3]).is_owned());

        // merge contiguous dimensions into a single dimension
        // (4, 6, 9) -> (4, 6 * 9)
        assert!(!a.reshape([4, 54]).is_owned());

        // merge contiguous dimensions and then split
        // (4, [6, 9]) -> (4, [3, 6, 3])
        assert!(!a.reshape([4, 3, 6, 3]).is_owned());

        // reshape that requires clone (outputs owned tensor)

        // merge non-contiguous dimensions
        // (4, 6, 9) -> (4 * 6, 9)
        assert!(a.reshape([24, 9]).is_owned());
        // (4, 6, 9) -> (4 * 6 * 9)
        assert!(a.reshape(-1).is_owned());
        // (4, 6, 9) -> (4 * [3, 2], 9)
        assert!(a.reshape([12, 2, 9]).is_owned());
    }

    #[test]
    fn elaborated_clone_occasion_col() {
        crate::specify_test!("elaborated_clone_occasion_col");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(ColMajor);

        // some strided tensor
        // contiguous situation: ([4, 6], 9), or say the first two dimensions are contiguous
        // this is different to  (4, [6, 9]) in row major case
        let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
        println!("{:?}", a.layout());
        // 3-Dim (dyn), contiguous: f
        // shape: [4, 6, 9], stride: [1, 4, 32], offset: 0

        // merge contiguous dimensions into a single dimension
        // (4, 6, 9) -> (4, 6 * 9)
        assert!(a.reshape([4, 54]).is_owned());
        // ([4, 6], 9) -> (4 * 6, 9)
        assert!(!a.reshape([24, 9]).is_owned());
    }

    #[test]
    fn reshape_with_args() {
        crate::specify_test!("reshape_with_args");

        let mut device = TESTCFG.device.clone();

        // Row-major reshape
        // iterated sequence: [0, 1, 2, 3, 4, 5]
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        println!("{a}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        let a_row = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &device);
        println!("{a_row}");
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert!(rt::allclose(a.reshape_with_args([3, 2], RowMajor), &a_row, None));

        // Column-major reshape
        // iterated sequence: [0, 3, 1, 4, 2, 5]
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        println!("{a}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        let a_col = rt::tensor_from_nested!([[0, 4], [3, 2], [1, 5]], &device);
        println!("{a_col}");
        // [[ 0 4]
        //  [ 3 2]
        //  [ 1 5]]
        assert!(rt::allclose(a.reshape_with_args([3, 2], ColMajor), &a_col, None));

        device.set_default_order(RowMajor);

        // some strided tensor
        // shape: (4, 6, 9), stride: (72, 9, 1), not c-contiguous
        // contiguous situation: (4, [6, 9]), or say the last two dimensions are contiguous
        let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
        assert_eq!(a.shape(), &[4, 6, 9]);
        assert_eq!(a.stride(), &[72, 9, 1]);
        assert!(!a.c_contig());

        // reshape that does not require clone (outputs tensor view)

        // split a single dimension into multiple dimensions
        // (4, 6, 9) -> ([2, 2], 6, 9)
        assert!(a.reshape_with_args_f([2, 2, 6, 9], false).is_ok());
        // (4, 6, 9) -> (4, [3, 2], 9)
        assert!(a.reshape_with_args_f([4, 3, 2, 9], false).is_ok());
        // (4, 6, 9) -> (4, [2, 3], [3, 3])
        assert!(a.reshape_with_args_f([4, 2, 3, 3, 3], false).is_ok());

        // merge contiguous dimensions into a single dimension
        // (4, 6, 9) -> (4, 6 * 9)
        assert!(a.reshape_with_args_f([4, 54], false).is_ok());

        // merge contiguous dimensions and then split
        // (4, [6, 9]) -> (4, [3, 6, 3])
        assert!(a.reshape_with_args_f([4, 3, 6, 3], false).is_ok());

        // reshape that requires clone (outputs owned tensor)

        // merge non-contiguous dimensions
        // (4, 6, 9) -> (4 * 6, 9)
        assert!(a.reshape_with_args_f([24, 9], false).is_err());
        // (4, 6, 9) -> (4 * 6 * 9)
        assert!(a.reshape_with_args_f([-1], false).is_err());
        // (4, 6, 9) -> (4 * [3, 2], 9)
        assert!(a.reshape_with_args_f([12, 2, 9], false).is_err());
    }

    #[test]
    fn into_shape() {
        crate::specify_test!("into_shape");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        println!("a: {:?}", a);

        // shape: (4, 6, 9), stride: (-54, 9, 1), not c-contiguous
        // contiguous situation: (4, [6, 9]); the first dimension is reversed
        let a = rt::arange((216, &device)).into_shape([4, 6, 9]).into_flip(0);
        let a_ptr = a.raw().as_ptr();
        let b = a.into_shape([4, 54]);
        let b_ptr = b.raw().as_ptr();
        // contiguous dims merged, no data clone happened
        assert_eq!(a_ptr, b_ptr);

        // shape: (4, 6, 9), stride: (-54, 9, 1), not c-contiguous
        // contiguous situation: (4, [6, 9]); the first dimension is reversed
        let a = rt::arange((216, &device)).into_shape([4, 6, 9]).into_flip(0);
        let a_ptr = a.raw().as_ptr();
        let b = a.into_shape([24, 9]);
        let b_ptr = b.raw().as_ptr();
        // layout not compatible, data clone happened
        assert_ne!(a_ptr, b_ptr);

        // shape: (4, 6, 9), stride: (72, 9, 1), not c-contiguous
        // contiguous situation: (4, [6, 9]), or say the last two dimensions are contiguous
        let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
        let a_ptr = a.raw().as_ptr();
        let b = a.into_shape([4, 54]);
        let b_ptr = b.raw().as_ptr();
        // layout-compatible, but input tensor is not compact (216 < 288)
        assert_ne!(a_ptr, b_ptr);
    }

    #[test]
    fn overload_list() {
        crate::specify_test!("overload_list");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // shape = single integer: 1-D result
        let a = rt::arange((6, &device));
        println!("{}", a.reshape(6));
        // [ 0 1 2 3 4 5]
        assert_eq!(format!("{}", a.reshape(6)), "[ 0 1 2 3 4 5]");

        // shape = list: N-D result
        println!("{}", a.reshape([2, 3]));
        // [[ 0 1 2]
        //  [ 3 4 5]]
        assert_eq!(format!("{}", a.reshape([2, 3])), "[[ 0 1 2]\n [ 3 4 5]]");

        // a -1 entry infers the remaining dimension
        println!("{}", a.reshape([3, -1]));
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert_eq!(format!("{}", a.reshape([3, -1])), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");

        // into_shape consumes the tensor; integer and list shapes
        let b = rt::arange((6, &device)).into_shape(6);
        println!("{}", b);
        // [ 0 1 2 3 4 5]
        assert_eq!(format!("{}", b), "[ 0 1 2 3 4 5]");
        let b = rt::arange((6, &device)).into_shape([3, -1]);
        println!("{}", b);
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert_eq!(format!("{}", b), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");

        // reshape_with_args: every `args` overload
        let c = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);

        // args = bool (copy): true forces a copy, result is owned
        let d = c.reshape_with_args([3, 2], true);
        println!("{:?}", d.is_owned());
        // true
        assert!(d.is_owned());
        assert_eq!(format!("{}", d), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");

        // args = Option<bool> (copy): false forbids a copy (merging dims is viewable)
        let d = c.reshape_with_args([6], Some(false));
        println!("{}", d);
        // [ 0 1 2 3 4 5]
        assert_eq!(format!("{}", d), "[ 0 1 2 3 4 5]");

        // args = TensorOrder (reading order)
        let d = c.reshape_with_args([3, 2], ColMajor);
        println!("{}", d);
        // [[ 0 4]
        //  [ 3 2]
        //  [ 1 5]]
        assert_eq!(format!("{}", d), "[[ 0 4]\n [ 3 2]\n [ 1 5]]");

        // args = (order, copy: bool)
        let d = c.reshape_with_args([3, 2], (RowMajor, true));
        println!("{}", d);
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert_eq!(format!("{}", d), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");

        // args = (order, copy: Option<bool>)
        let d = c.reshape_with_args([6], (ColMajor, Some(true)));
        println!("{}", d);
        // [ 0 3 1 4 2 5]
        assert_eq!(format!("{}", d), "[ 0 3 1 4 2 5]");

        // change_shape consumes the tensor and returns a Cow
        let e = rt::arange((6, &device)).change_shape([3, -1]);
        println!("{}", e);
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert_eq!(format!("{}", e), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");
    }

    #[test]
    fn test_doc_with_args_order() {
        crate::specify_test!("test_doc_with_args_order");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let r = a.reshape_with_args([3, 2], RowMajor);
        println!("{r}");
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert_eq!(format!("{r}"), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");
        let c = a.reshape_with_args([3, 2], (ColMajor, true));
        println!("{c}");
        // [[ 0 4]
        //  [ 3 2]
        //  [ 1 5]]
        assert_eq!(format!("{c}"), "[[ 0 4]\n [ 3 2]\n [ 1 5]]");
        assert!(c.is_owned());
    }

    #[test]
    fn test_doc_change_shape_col_major() {
        crate::specify_test!("test_doc_change_shape_col_major");

        // Row-major device
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = a.change_shape([3, 2]);
        println!("{b}");
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        println!("{:?}", b.layout());
        // 2-Dim (dyn), contiguous: Cc
        // shape: [3, 2], stride: [2, 1], offset: 0
        assert_eq!(format!("{b}"), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");
        assert_eq!(
            format!("{:?}", b.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [3, 2], stride: [2, 1], offset: 0"
        );

        // Column-major device
        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);
        let a = rt::arange((6, &col_device)).into_shape([2, 3]);
        let b = a.change_shape([3, 2]);
        println!("{b}");
        // [[ 0 3]
        //  [ 1 4]
        //  [ 2 5]]
        println!("{:?}", b.layout());
        // 2-Dim (dyn), contiguous: Ff
        // shape: [3, 2], stride: [1, 3], offset: 0
        assert_eq!(format!("{b}"), "[[ 0 3]\n [ 1 4]\n [ 2 5]]");
        assert_eq!(
            format!("{:?}", b.layout()),
            "2-Dim (dyn), contiguous: Ff\nshape: [3, 2], stride: [1, 3], offset: 0"
        );
    }

    #[test]
    fn test_doc_into_shape_col_major() {
        crate::specify_test!("test_doc_into_shape_col_major");

        // Row-major device
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = a.into_shape([3, 2]);
        println!("{b}");
        // [[ 0 1]
        //  [ 2 3]
        //  [ 4 5]]
        assert_eq!(format!("{b}"), "[[ 0 1]\n [ 2 3]\n [ 4 5]]");

        // Column-major device
        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);
        let a = rt::arange((6, &col_device)).into_shape([2, 3]);
        let b = a.into_shape([3, 2]);
        println!("{b}");
        // [[ 0 3]
        //  [ 1 4]
        //  [ 2 5]]
        assert_eq!(format!("{b}"), "[[ 0 3]\n [ 1 4]\n [ 2 5]]");
    }
}
