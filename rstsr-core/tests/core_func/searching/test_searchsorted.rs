#[allow(unused_imports)]
use crate::test_utils::*;
use num::Complex;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod numpy_searchsorted {
    use super::*;
    static FUNC: &str = "numpy_searchsorted";

    #[test]
    fn test_searchsorted_basic() {
        // numpy: v2.5.2 | _core/tests/test_numeric.py::TestNonarrayArgs::test_searchsorted (L276)
        // arr = [-8, -5, -1, 3, 6, 10]; searchsorted(arr, 0) == 3
        crate::specify_test!("test_searchsorted_basic");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let arr = rt::tensor_from_nested!([-8, -5, -1, 3, 6, 10], &device);
        let v = rt::tensor_from_nested!([0], &device);
        assert_eq!(rt::searchsorted(&arr, &v, ()).to_vec(), vec![3]);
    }

    #[test]
    fn test_searchsorted_floats_nan() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_searchsorted_floats
        // (L3072) a = [0, 1, nan]; a.searchsorted(a, 'left') == [0, 1, 2]
        // a.searchsorted(a, 'right') == [1, 2, 3]
        crate::specify_test!("test_searchsorted_floats_nan");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([0.0_f64, 1.0, f64::NAN], &device);
        let left = rt::searchsorted(&a, &a, "left").to_vec();
        assert_eq!(left, vec![0, 1, 2]);
        let right = rt::searchsorted(&a, &a, "right").to_vec();
        assert_eq!(right, vec![1, 2, 3]);
    }

    #[test]
    fn test_searchsorted_with_sorter() {
        // numpy: v2.5.2 |
        // _core/tests/test_multiarray.py::TestMethods::test_searchsorted_with_sorter (L3225)
        // case 1: b.searchsorted(k) == a.searchsorted(k, sorter=a.argsort())
        // where b = sort(a).
        crate::specify_test!("test_searchsorted_with_sorter");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([3, 1, 4, 1, 5, 9, 2, 6], &device);
        let s = a.argsort(()).to_vec();
        let b = rt::sort(&a, ());
        let k = rt::tensor_from_nested!([0, 2, 3, 6, 10], &device);
        assert_equal(rt::searchsorted(&b, &k, ()), rt::searchsorted(&a, &k, (SearchSide::Left, s)), None);

        // case 2: a = [0, 1, 2, 3, 5] * 20; side='left' + sorter -> [0, 20, 40, 60, 80];
        // side='right' + sorter -> [20, 40, 60, 80, 100]
        // a = [0, 1, 2, 3, 5] repeated 20 times
        let block = vec![0_usize, 1, 2, 3, 5];
        let mut a = Vec::with_capacity(100);
        for _ in 0..20 {
            a.extend_from_slice(&block);
        }
        let a = rt::asarray((a, &device));
        // stable argsort gives the block-wise permutation
        let s_vec = a.argsort(()).to_vec();
        let k = rt::tensor_from_nested!([0_usize, 1, 2, 3, 5], &device);
        let expected_left = vec![0_usize, 20, 40, 60, 80];
        let expected_right = vec![20_usize, 40, 60, 80, 100];
        assert_eq!(rt::searchsorted(&a, &k, (SearchSide::Left, s_vec.clone())).to_vec(), expected_left);
        assert_eq!(rt::searchsorted(&a, &k, (SearchSide::Right, s_vec)).to_vec(), expected_right);
    }

    #[test]
    fn test_searchsorted_return_type() {
        // numpy: v2.5.2 |
        // _core/tests/test_multiarray.py::TestMethods::test_searchsorted_return_type (L3304)
        // the result dtype is the default index dtype (usize here)
        crate::specify_test!("test_searchsorted_return_type");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 3, 5], &device);
        let v = rt::tensor_from_nested!([4], &device);
        let out = rt::searchsorted(&a, &v, ());
        assert_eq!(out.shape(), &[1]);
        assert_eq!(out.to_vec(), vec![2]);
    }

    #[test]
    fn test_searchsorted_n_elements() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_searchsorted_n_elements
        // (L3112) boundary behavior for 0-, 1- and all-equal-element x1.
        crate::specify_test!("test_searchsorted_n_elements");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let k = rt::tensor_from_nested!([0, 1, 2], &device);

        // 0 elements: all zeros
        let a0: Tensor<i32, _> = rt::zeros(([0], &device));
        assert_eq!(rt::searchsorted(&a0, &k, "left").to_vec(), vec![0, 0, 0]);
        assert_eq!(rt::searchsorted(&a0, &k, "right").to_vec(), vec![0, 0, 0]);

        // 1 element
        let a1: Tensor<i32, _> = rt::ones(([1], &device));
        assert_eq!(rt::searchsorted(&a1, &k, "left").to_vec(), vec![0, 0, 1]);
        assert_eq!(rt::searchsorted(&a1, &k, "right").to_vec(), vec![0, 1, 1]);

        // all elements equal
        let a2: Tensor<i32, _> = rt::ones(([2], &device));
        assert_eq!(rt::searchsorted(&a2, &k, "left").to_vec(), vec![0, 0, 2]);
        assert_eq!(rt::searchsorted(&a2, &k, "right").to_vec(), vec![0, 2, 2]);
    }

    #[test]
    fn test_searchsorted_resetting() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_searchsorted_resetting
        // (L3149) query keys need not be monotonic (binsearch index resets).
        crate::specify_test!("test_searchsorted_resetting");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((5, &device)); // [0, 1, 2, 3, 4]
        let k = rt::tensor_from_nested!([6, 5, 4], &device);
        assert_eq!(rt::searchsorted(&a, &k, "left").to_vec(), vec![5, 5, 4]);
        assert_eq!(rt::searchsorted(&a, &k, "right").to_vec(), vec![5, 5, 5]);
    }
}

#[cfg(test)]
mod custom_searchsorted {
    use super::*;
    static FUNC: &str = "custom_searchsorted";

    #[test]
    fn test_side_left_right_boundaries() {
        // side left/right differ exactly at exact matches
        crate::specify_test!("test_side_left_right_boundaries");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([10, 20, 30, 40], &device);
        let k = rt::tensor_from_nested!([10, 15, 20, 25, 30, 45], &device);
        assert_eq!(rt::searchsorted(&a, &k, "left").to_vec(), vec![0, 1, 1, 2, 2, 4]);
        assert_eq!(rt::searchsorted(&a, &k, "right").to_vec(), vec![1, 1, 2, 2, 3, 4]);
    }

    #[test]
    fn test_multidim_v() {
        // output shape equals the values' shape
        crate::specify_test!("test_multidim_v");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 3, 5, 7], &device);
        let k = rt::tensor_from_nested!([[0, 2], [4, 9]], &device);
        let out = rt::searchsorted(&a, &k, ());
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.layout().offset(), 0);
        assert!(out.layout().c_contig());
        let expected = rt::tensor_from_nested!([[0, 1], [2, 4]], &device);
        assert_equal(out, &expected, None);

        let k3 = rt::tensor_from_nested!([[[0, 2], [4, 9]], [[1, 6], [3, 10]]], &device);
        let out3 = rt::searchsorted(&a, &k3, ());
        assert_eq!(out3.shape(), &[2, 2, 2]);
        assert!(out3.layout().c_contig());
        let expected3 = rt::tensor_from_nested!([[[0, 1], [2, 4]], [[0, 3], [1, 4]]], &device);
        assert_equal(out3, &expected3, None);
    }

    #[test]
    fn test_ndim1_required() {
        // x1 must be one-dimensional (2-D and 0-D x1 are rejected)
        crate::specify_test!("test_ndim1_required");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let v = rt::tensor_from_nested!([1], &device);
        let err = rt::searchsorted_f(&a, &v, ()).unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_)));
        assert!(format!("{err:?}").contains("one-dimensional x1"), "unexpected error: {err:?}");
        let scalar: Tensor<i32, _> = rt::full(([], 1, &device));
        let err = rt::searchsorted_f(&scalar, &v, ()).unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_)));
    }

    #[test]
    fn test_invalid_side() {
        crate::specify_test!("test_invalid_side");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 3, 5], &device);
        let v = rt::tensor_from_nested!([4], &device);
        let err = <SearchSortedArgs as TryFrom<&str>>::try_from("middle").unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_)));
        assert!(format!("{err:?}").contains("side must be 'left' or 'right'"), "unexpected error: {err:?}");
        assert!(rt::searchsorted_f(&a, &v, "middle").is_err());
    }

    #[test]
    fn test_empty_inputs() {
        // empty x2 returns an empty output; empty x1 against nonempty x2 yields zeros
        crate::specify_test!("test_empty_inputs");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 3, 5], &device);
        let empty_x2: Tensor<i32, _> = rt::zeros(([0], &device));
        let out = rt::searchsorted(&a, &empty_x2, ());
        assert_eq!(out.shape().as_slice(), &[0]);
        assert_eq!(out.layout().offset(), 0);
        assert_eq!(out.layout().size(), 0);

        let empty_x1: Tensor<i32, _> = rt::zeros(([0], &device));
        let k = rt::tensor_from_nested!([1, 3, 5], &device);
        assert_eq!(rt::searchsorted(&empty_x1, &k, "left").to_vec(), vec![0, 0, 0]);
        assert_eq!(rt::searchsorted(&empty_x1, &k, "right").to_vec(), vec![0, 0, 0]);

        let both = rt::searchsorted(&empty_x1, &empty_x2, ());
        assert_eq!(both.shape().as_slice(), &[0]);
    }

    #[test]
    fn test_invalid_sorter() {
        // numpy: v2.5.2 |
        // _core/tests/test_multiarray.py::TestMethods::test_searchsorted_with_invalid_sorter
        // (L3211) wrong-length or out-of-range sorter raises (host validation only; no
        // permutation/sortedness check)
        crate::specify_test!("test_invalid_sorter");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 3, 5], &device);
        let v = rt::tensor_from_nested!([4], &device);
        // wrong length
        let err = rt::searchsorted_f(&a, &v, (SearchSide::Left, vec![0, 1])).unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_)));
        assert!(format!("{err:?}").contains("same length as x1"), "unexpected error: {err:?}");
        // out-of-range entry
        let err = rt::searchsorted_f(&a, &v, (SearchSide::Left, vec![0, 1, 5])).unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_)));
        assert!(format!("{err:?}").contains("within x1 bounds"), "unexpected error: {err:?}");

        // empty x1 with a nonempty sorter: length mismatch
        let empty_x1: Tensor<i32, _> = rt::zeros(([0], &device));
        let err = rt::searchsorted_f(&empty_x1, &v, (SearchSide::Left, vec![0])).unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_)));
        // empty x1 + empty sorter + nonempty x2 is accepted and yields zeros
        assert_eq!(rt::searchsorted(&empty_x1, &v, (SearchSide::Left, Vec::<usize>::new())).to_vec(), vec![0]);
        // empty x2 still validates the sorter
        let empty_x2: Tensor<i32, _> = rt::zeros(([0], &device));
        let err = rt::searchsorted_f(&a, &empty_x2, (SearchSide::Left, vec![0])).unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_)));
    }

    #[test]
    fn test_invalid_side_through_f() {
        // invalid side surfaces as Err through searchsorted_f's TryInto (no panic)
        crate::specify_test!("test_invalid_side_through_f");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 3, 5], &device);
        let v = rt::tensor_from_nested!([4], &device);
        let err = rt::searchsorted_f(&a, &v, "middle").unwrap_err();
        assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_)));
        assert!(format!("{err:?}").contains("side must be 'left' or 'right'"), "unexpected error: {err:?}");
    }

    #[test]
    fn test_strided_x1() {
        // strided, offset and negative-stride x1 views are read through their layouts
        crate::specify_test!("test_strided_x1");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let base = rt::arange((12, &device)); // 0..11
        let a = base.i((slice!(0, None, 3),)); // [0, 3, 6, 9]
        let k = rt::tensor_from_nested!([2, 3, 4, 7, 9, 10], &device);
        let out = rt::searchsorted(&a, &k, ());
        // sorted x1 = [0, 3, 6, 9]: 2->1, 3->1, 4->2, 7->3, 9->3, 10->4
        assert_eq!(out.to_vec(), vec![1, 1, 2, 3, 3, 4]);

        // offset + step view: [2, 4, 6, 8]
        let a2 = base.i((slice!(2, Some(9), 2),));
        assert_eq!(a2.layout().offset(), 2);
        let k2 = rt::tensor_from_nested!([1, 2, 4, 9], &device);
        assert_eq!(rt::searchsorted(&a2, &k2, "left").to_vec(), vec![0, 0, 1, 4]);

        // negative-stride view of a descending base: [0, 1, 3, 5, 7, 9]
        let desc = rt::tensor_from_nested!([9, 7, 5, 3, 1, 0], &device);
        let rev = desc.i((slice!(None, None, -1),));
        assert!(rev.layout().stride()[0] < 0);
        let k3 = rt::tensor_from_nested!([0, 2, 5, 9, 10], &device);
        assert_eq!(rt::searchsorted(&rev, &k3, "left").to_vec(), vec![0, 2, 3, 5, 6]);
        assert_eq!(rt::searchsorted(&rev, &k3, "right").to_vec(), vec![1, 2, 4, 6, 6]);
    }

    #[test]
    fn test_complex_order_and_nan() {
        // Complex ExtSortCmp order: finite before NaN-bearing; NaN-bearing part-wise with
        // NaN components last; signed-zero components compare equal. Expected values from
        // NumPy 2.4.6 and the CPU serial oracle.
        crate::specify_test!("test_complex_order_and_nan");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let c = |re: f64, im: f64| Complex::new(re, im);
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let x1 = rt::asarray((
            vec![
                c(-1.0, 0.0),
                c(0.0, 1.0),
                c(1.0, -0.0),
                c(1.0, 0.0),
                c(1.0, 2.0),
                c(2.0, 0.0),
                c(inf, 0.0),
                c(-1.0, nan),
                c(1.0, nan),
                c(2.0, nan),
                c(nan, 0.0),
                c(nan, 1.0),
                c(nan, nan),
            ],
            &device,
        ));
        let keys = rt::asarray((
            vec![
                c(-2.0, 0.0),
                c(-1.0, 0.0),
                c(-1.0, 1.0),
                c(0.0, 1.0),
                c(1.0, -0.0),
                c(1.0, 0.0),
                c(1.0, 2.0),
                c(2.0, 0.0),
                c(inf, 0.0),
                c(-1.0, nan),
                c(0.0, nan),
                c(1.0, nan),
                c(2.0, nan),
                c(nan, 0.0),
                c(nan, 1.0),
                c(nan, nan),
            ],
            &device,
        ));
        assert_eq!(rt::searchsorted(&x1, &keys, "left").to_vec(), vec![
            0, 0, 1, 1, 2, 2, 4, 5, 6, 7, 8, 8, 9, 10, 11, 12
        ]);
        assert_eq!(rt::searchsorted(&x1, &keys, "right").to_vec(), vec![
            0, 1, 1, 2, 4, 4, 5, 6, 7, 8, 8, 9, 10, 11, 12, 13
        ]);
    }

    #[test]
    fn test_real_special_values() {
        // Real specials: ±inf, ±0 equality, ±minimum subnormal, qNaN sign/payload variants and
        // sNaN last (all NaN compare equal under ExtSortCmp; no bit-preservation claim).
        crate::specify_test!("test_real_special_values");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let min_sub = f64::from_bits(1);
        let neg_min_sub = -min_sub;
        let qnan = f64::from_bits(0x7ff8_0000_0000_0001);
        let neg_qnan = f64::from_bits(0xfff8_0000_0000_0001);
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        let x1 = rt::asarray((
            vec![f64::NEG_INFINITY, -1.0, neg_min_sub, -0.0, 0.0, min_sub, 1.0, f64::INFINITY, qnan, neg_qnan, snan],
            &device,
        ));
        let keys = rt::asarray((
            vec![f64::NEG_INFINITY, neg_min_sub, -0.0, 0.0, min_sub, 1.0, f64::INFINITY, qnan, neg_qnan, snan],
            &device,
        ));
        assert_eq!(rt::searchsorted(&x1, &keys, "left").to_vec(), vec![0, 2, 3, 3, 5, 6, 7, 8, 8, 8]);
        assert_eq!(rt::searchsorted(&x1, &keys, "right").to_vec(), vec![1, 3, 5, 5, 6, 7, 8, 11, 11, 11]);
    }

    #[test]
    fn test_zerodim_x2_and_offset() {
        // 0-D x2 and 0-D output, including a scalar-indexed 0-D view with nonzero offset.
        crate::specify_test!("test_zerodim_x2_and_offset");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let x1 = rt::tensor_from_nested!([1, 3, 5], &device);
        let x2 = rt::asarray((vec![3i32], &device)).into_shape([] as [usize; 0]);
        assert_eq!(x2.shape().as_slice(), &[] as &[usize]);
        let left = rt::searchsorted(&x1, &x2, "left");
        assert_eq!(left.shape().as_slice(), &[] as &[usize]);
        assert_eq!(left.layout().offset(), 0);
        assert_eq!(left.to_scalar(), 1);
        assert_eq!(rt::searchsorted(&x1, &x2, "right").to_scalar(), 2);

        // Scalar-indexed 0-D view: x1[2] = 5; layout offset is 2.
        let base = rt::tensor_from_nested!([1, 3, 5, 7], &device);
        let v = base.i((2,));
        assert_eq!(v.layout().offset(), 2);
        assert_eq!(v.shape().as_slice(), &[] as &[usize]);
        let left = rt::searchsorted(&x1, &v, "left");
        assert_eq!(left.shape().as_slice(), &[] as &[usize]);
        assert_eq!(left.to_scalar(), 2);
        assert_eq!(rt::searchsorted(&x1, &v, "right").to_scalar(), 3);

        // Empty x1 with 0-D x2 yields zero; empty x2 preserves its shape.
        let empty_x1: Tensor<i32, _> = rt::zeros(([0], &device));
        assert_eq!(rt::searchsorted(&empty_x1, &x2, "left").to_scalar(), 0);
        assert_eq!(rt::searchsorted(&empty_x1, &x2, "right").to_scalar(), 0);
        let empty_x2: Tensor<i32, _> = rt::zeros(([0], &device));
        let out = rt::searchsorted(&x1, &empty_x2, ());
        assert_eq!(out.shape().as_slice(), &[0]);
        let both = rt::searchsorted(&empty_x1, &empty_x2, ());
        assert_eq!(both.shape().as_slice(), &[0]);
    }

    #[test]
    fn test_output_layout_default_order() {
        // Output is fresh, offset 0, contiguous in the device's default order; logical values
        // are identical under RowMajor and ColMajor.
        crate::specify_test!("test_output_layout_default_order");

        let mut dev_row = TESTCFG.device.clone();
        dev_row.set_default_order(RowMajor);
        let mut dev_col = TESTCFG.device.clone();
        dev_col.set_default_order(ColMajor);

        let x1_row = rt::tensor_from_nested!([0, 2, 4, 6], &dev_row);
        let x2_row = rt::tensor_from_nested!([[7, 1, 5], [3, 9, 0]], &dev_row);
        let out_row = rt::searchsorted(&x1_row, &x2_row, ());
        assert_eq!(out_row.shape().as_slice(), &[2, 3]);
        assert_eq!(out_row.layout().offset(), 0);
        assert_eq!(out_row.layout().stride().as_slice(), &[3, 1]);
        assert!(out_row.layout().c_contig());
        let expected_row = rt::tensor_from_nested!([[4usize, 1, 3], [2, 4, 0]], &dev_row);
        assert_equal(&out_row, &expected_row, None);

        let x1_col = rt::tensor_from_nested!([0, 2, 4, 6], &dev_col);
        let x2_col = rt::tensor_from_nested!([[7, 1, 5], [3, 9, 0]], &dev_col);
        let out_col = rt::searchsorted(&x1_col, &x2_col, ());
        assert_eq!(out_col.shape().as_slice(), &[2, 3]);
        assert_eq!(out_col.layout().offset(), 0);
        assert_eq!(out_col.layout().stride().as_slice(), &[1, 2]);
        assert!(out_col.layout().f_contig());
        let expected_col = rt::tensor_from_nested!([[4usize, 1, 3], [2, 4, 0]], &dev_col);
        assert_equal(&out_col, &expected_col, None);

        // 1-D output is contiguous (and order-independent) under both orders.
        let v_row = rt::tensor_from_nested!([7, 1, 5], &dev_row);
        let out1_row = rt::searchsorted(&x1_row, &v_row, ());
        assert_eq!(out1_row.layout().stride().as_slice(), &[1]);
        assert!(out1_row.layout().c_contig() && out1_row.layout().f_contig());
        let v_col = rt::tensor_from_nested!([7, 1, 5], &dev_col);
        let out1_col = rt::searchsorted(&x1_col, &v_col, ());
        assert_eq!(out1_col.layout().stride().as_slice(), &[1]);
        assert!(out1_col.layout().c_contig() && out1_col.layout().f_contig());
    }

    #[test]
    fn test_sorter_ties_and_nan() {
        // Host sorter semantics: positions index x1[sorter]; ties and NaN tails match searching
        // the explicitly permuted sequence. Fixed valid permutations only (no argsort dependency).
        crate::specify_test!("test_sorter_ties_and_nan");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // Integer ties: x1[sorter] = [0, 1, 1, 2, 2, 2].
        let a = rt::tensor_from_nested!([2, 1, 2, 0, 2, 1], &device);
        let sorter = vec![3usize, 1, 5, 0, 2, 4];
        let b = rt::tensor_from_nested!([0, 1, 1, 2, 2, 2], &device);
        let k = rt::tensor_from_nested!([0, 1, 2, 3], &device);
        for side in ["left", "right"] {
            assert_eq!(
                rt::searchsorted(&a, &k, (side, sorter.clone())).to_vec(),
                rt::searchsorted(&b, &k, side).to_vec()
            );
        }
        assert_eq!(rt::searchsorted(&a, &k, ("left", sorter.clone())).to_vec(), vec![0, 1, 3, 6]);
        assert_eq!(rt::searchsorted(&a, &k, ("right", sorter)).to_vec(), vec![1, 3, 6, 6]);

        // NaN tail: x1[sorter2] = [-1.0, 0.0, 1.0, NaN, NaN].
        let nan = f64::NAN;
        let a2 = rt::asarray((vec![1.0_f64, nan, 0.0, nan, -1.0], &device));
        let sorter2 = vec![4usize, 2, 0, 1, 3];
        let b2 = rt::asarray((vec![-1.0_f64, 0.0, 1.0, nan, nan], &device));
        let k2 = rt::asarray((vec![0.0_f64, nan, 2.0, f64::NEG_INFINITY], &device));
        for side in ["left", "right"] {
            assert_eq!(
                rt::searchsorted(&a2, &k2, (side, sorter2.clone())).to_vec(),
                rt::searchsorted(&b2, &k2, side).to_vec()
            );
        }
        assert_eq!(rt::searchsorted(&a2, &k2, ("left", sorter2.clone())).to_vec(), vec![1, 3, 3, 0]);
        assert_eq!(rt::searchsorted(&a2, &k2, ("right", sorter2)).to_vec(), vec![2, 5, 3, 0]);

        // Strided/offset x1 (offset 3, stride -1) with a tie-preserving sorter:
        // x1 = [0, 40, 40, 60], x1[sorter] = [0, 40, 40, 60].
        let base = rt::tensor_from_nested!([60i32, 40, 40, 0], &device);
        let view = base.i((slice!(None, None, -1),));
        assert_eq!(view.layout().offset(), 3);
        assert!(view.layout().stride()[0] < 0);
        let sorter3 = vec![0usize, 2, 1, 3];
        let b3 = rt::tensor_from_nested!([0i32, 40, 40, 60], &device);
        let k3 = rt::tensor_from_nested!([0i32, 20, 40, 60, 80], &device);
        for side in ["left", "right"] {
            assert_eq!(
                rt::searchsorted(&view, &k3, (side, sorter3.clone())).to_vec(),
                rt::searchsorted(&b3, &k3, side).to_vec()
            );
        }
        assert_eq!(rt::searchsorted(&view, &k3, ("left", sorter3.clone())).to_vec(), vec![0, 1, 1, 3, 4]);
        assert_eq!(rt::searchsorted(&view, &k3, ("right", sorter3)).to_vec(), vec![1, 1, 3, 4, 4]);
    }
}

#[cfg(test)]
mod arg_overloads {
    use super::*;
    static FUNC: &str = "arg_overloads";

    #[test]
    fn test_searchsorted_args_forms() {
        // `SearchSortedArgs` overloads: side / sorter / (side, sorter) / () / None
        crate::specify_test!("test_searchsorted_args_forms");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let x1 = rt::tensor_from_nested!([1, 3, 5], &device);
        let x2 = rt::tensor_from_nested!([0, 3, 6], &device);

        assert_eq!(x1.searchsorted(&x2, ()).to_vec(), vec![0, 1, 3]);
        assert_eq!(x1.searchsorted(&x2, None).to_vec(), vec![0, 1, 3]);
        assert_eq!(x1.searchsorted(&x2, "left").to_vec(), vec![0, 1, 3]);
        assert_eq!(x1.searchsorted(&x2, "right").to_vec(), vec![0, 2, 3]);
        assert_eq!(x1.searchsorted(&x2, SearchSide::Right).to_vec(), vec![0, 2, 3]);

        // explicit struct, owned strings, Vec/&Vec and both tuple forms
        assert_eq!(x1.searchsorted(&x2, SearchSortedArgs { side: SearchSide::Right, sorter: None }).to_vec(), vec![
            0, 2, 3
        ]);
        assert_eq!(x1.searchsorted(&x2, "right".to_string()).to_vec(), vec![0, 2, 3]);
        assert_eq!(x1.searchsorted(&x2, &"right".to_string()).to_vec(), vec![0, 2, 3]);
        let identity = vec![0usize, 1, 2];
        assert_eq!(x1.searchsorted(&x2, &identity).to_vec(), vec![0, 1, 3]);
        assert_eq!(x1.searchsorted(&x2, identity.clone()).to_vec(), vec![0, 1, 3]);
        assert_eq!(x1.searchsorted(&x2, (SearchSide::Right, identity.clone())).to_vec(), vec![0, 2, 3]);
        assert_eq!(x1.searchsorted(&x2, ("left", identity.clone())).to_vec(), vec![0, 1, 3]);
        assert_eq!(x1.searchsorted(&x2, SearchSide::from(true)).to_vec(), vec![0, 2, 3]);

        // sorter path: sort(a).searchsorted(k) == a.searchsorted(k, sorter=a.argsort())
        let a = rt::tensor_from_nested!([3, 1, 4, 1, 5], &device);
        let s = a.argsort(()).to_vec();
        let b = rt::sort(&a, ());
        let k = rt::tensor_from_nested!([1, 4], &device);
        assert_equal(b.searchsorted(&k, ()), a.searchsorted(&k, (SearchSide::Left, s)), None);
    }
}
