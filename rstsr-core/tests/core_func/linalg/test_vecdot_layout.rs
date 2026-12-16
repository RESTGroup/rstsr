#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod numpy_vecdot {
    use super::*;
    static FUNC: &str = "numpy_vecdot";

    #[test]
    fn test_vecdot_broadcast() {
        // NumPy v2.5.2, _core/tests/test_ufunc.py, TestUfunc::test_broadcast (line 942)
        crate::specify_test!("test_vecdot_broadcast");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // msg = "broadcast"
        // a = np.arange(4).reshape((2, 1, 2))
        // b = np.arange(4).reshape((1, 2, 2))
        // assert_array_equal(np.vecdot(a, b), np.sum(a * b, axis=-1), err_msg=msg)
        let a = rt::arange((4, &device)).into_shape([2, 1, 2]);
        let b = rt::arange((4, &device)).into_shape([1, 2, 2]);
        let result = rt::vecdot(&a, &b, None);
        let expected = rt::sum_axes(&a * &b, -1);
        assert_equal(&result, &expected, None);

        // msg = "extend & broadcast loop dimensions"
        // b = np.arange(4).reshape((2, 2))
        // assert_array_equal(np.vecdot(a, b), np.sum(a * b, axis=-1), err_msg=msg)
        let b2 = rt::arange((4, &device)).into_shape([2, 2]);
        let result2 = rt::vecdot(&a, &b2, None);
        let expected2 = rt::sum_axes(&a * &b2, -1);
        assert_equal(&result2, &expected2, None);
    }
}

#[cfg(test)]
mod custom_vecdot {
    use super::*;
    static FUNC: &str = "custom_vecdot";

    #[test]
    fn test_vecdot_non_contiguous() {
        crate::specify_test!("test_vecdot_non_contiguous");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // Non-contiguous arrays (strided views)
        let a = rt::arange((12, &device)).into_shape([3, 4]);
        let b = rt::arange((8, 20, &device)).into_shape([3, 4]);

        // Take every other column
        let a_view = a.i((.., slice!(None, None, 2)));
        let b_view = b.i((.., slice!(None, None, 2)));

        let result = rt::vecdot(&a_view, &b_view, None);
        let expect = rt::asarray((vec![20, 132, 308], &device));
        assert!(rt::allclose(result, expect, None));
    }

    #[test]
    fn test_vecdot_empty_col_major() {
        crate::specify_test!("test_vecdot_empty_col_major");

        // An empty contraction still allocates a fresh dense result from the device's
        // default order (inside the K/default iterator arm), here ColMajor.
        let mut device = TESTCFG.device.clone();
        device.set_default_order(ColMajor);

        // A broadcast empty contraction has a dense, non-broadcast fresh result.
        let a: Tensor<i32, _> = rt::zeros(([2, 1, 0], &device));
        let b: Tensor<i32, _> = rt::zeros(([1, 3, 0], &device));
        let result = rt::vecdot(&a, &b, None);
        let expected: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        assert_equal(&result, &expected, None);
        assert_eq!(result.stride(), &[1, 2]);
    }

    #[test]
    fn test_vecdot_both_broadcast() {
        crate::specify_test!("test_vecdot_both_broadcast");

        // Both operands broadcast along every output axis: the fresh result must still be dense
        // in the device default order, never a zero-stride broadcast layout.
        for (order, stride) in [(RowMajor, [3isize, 1]), (ColMajor, [1isize, 2])] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);
            let base_a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3, 4], &device)).into_shape([1, 1, 4]);
            let base_b: Tensor<i32, _, _> = rt::asarray((vec![5i32, 6, 7, 8], &device)).into_shape([1, 1, 4]);
            let a = rt::broadcast_to(&base_a, vec![2, 3, 4]);
            let b = rt::broadcast_to(&base_b, vec![2, 3, 4]);
            let result = rt::vecdot(&a, &b, None);
            let expected: Tensor<i32, _, _> = rt::full(([2, 3], 70i32, &device));
            assert_equal(&result, &expected, None);
            assert_eq!(result.stride(), &stride[..]);
        }
    }
}

#[cfg(test)]
mod custom_ext_vecdot {
    use super::*;
    static FUNC: &str = "custom_ext_vecdot";

    #[test]
    fn test_ext_vecdot_both_broadcast() {
        crate::specify_test!("test_ext_vecdot_both_broadcast");

        // Both operands broadcast along every output axis: the fresh result must still be dense
        // in the device default order, never a zero-stride broadcast layout.
        for (order, stride) in [(RowMajor, [3isize, 1]), (ColMajor, [1isize, 2])] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);
            let base_a: Tensor<u8, _, _> = rt::asarray((vec![1u8, 2, 3, 4], &device)).into_shape([1, 1, 4]);
            let base_b: Tensor<u16, _, _> = rt::asarray((vec![5u16, 6, 7, 8], &device)).into_shape([1, 1, 4]);
            let a = rt::broadcast_to(&base_a, vec![2, 3, 4]);
            let b = rt::broadcast_to(&base_b, vec![2, 3, 4]);
            let result = rt::ext_vecdot(&a, &b, None);
            let expected: Tensor<u16, _, _> = rt::full(([2, 3], 70u16, &device));
            assert_equal(&result, &expected, None);
            assert_eq!(result.stride(), &stride[..]);
        }
    }

    #[test]
    fn test_ext_vecdot_empty_both_broadcast() {
        crate::specify_test!("test_ext_vecdot_empty_both_broadcast");

        // An empty contraction with broadcast output axes still has one zero per output, and the
        // fresh result layout follows the device default order.
        for (order, stride) in [(RowMajor, [3isize, 1]), (ColMajor, [1isize, 2])] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);
            let a: Tensor<u8, _, _> = rt::zeros(([2, 1, 0], &device));
            let b: Tensor<u16, _, _> = rt::zeros(([1, 3, 0], &device));
            let result = rt::ext_vecdot(&a, &b, None);
            let expected: Tensor<u16, _, _> = rt::zeros(([2, 3], &device));
            assert_equal(&result, &expected, None);
            assert_eq!(result.stride(), &stride[..]);
        }
    }
}
