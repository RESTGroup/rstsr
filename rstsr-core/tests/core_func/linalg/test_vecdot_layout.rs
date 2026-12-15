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
}
