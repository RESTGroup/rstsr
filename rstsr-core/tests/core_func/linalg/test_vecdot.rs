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
    fn test_vecdot_basic() {
        // NumPy v2.5.2, _core/tests/test_ufunc.py, TestUfunc::test_vecdot (line 812)
        crate::specify_test!("test_vecdot_basic");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // arr1 = np.arange(6).reshape((2, 3))
        // arr2 = np.arange(3).reshape((1, 3))
        // actual = np.vecdot(arr1, arr2)
        // expected = np.array([5, 14])
        let arr1 = rt::arange((6, &device)).into_shape([2, 3]);
        let arr2 = rt::arange((3, &device)).into_shape([1, 3]);
        let actual = rt::vecdot(&arr1, &arr2, None);
        let expected = rt::tensor_from_nested!([5, 14], &device);
        assert_equal(&actual, &expected, None);

        // actual2 = np.vecdot(arr1.T, arr2.T, axis=-2)
        // assert_array_equal(actual2, expected)
        let actual2 = rt::vecdot(arr1.t(), arr2.t(), -2);
        assert_equal(&actual2, &expected, None);
    }

    #[test]
    fn test_vecdot_broadcast_fails() {
        // NumPy v2.5.2, _core/tests/test_ufunc.py, TestUfunc::test_broadcast (line 942)
        crate::specify_test!("test_vecdot_broadcast_fails");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // Broadcast in core dimensions should fail
        // a = np.arange(8).reshape((4, 2))
        // b = np.arange(4).reshape((4, 1))
        // assert_raises(ValueError, np.vecdot, a, b)
        let a = rt::arange((8, &device)).into_shape([4, 2]);
        let b = rt::arange((4, &device)).into_shape([4, 1]);
        assert!(rt::vecdot_f(&a, &b, None).is_err());

        // Extend core dimensions should fail
        // a = np.arange(8).reshape((4, 2))
        // b = np.array(7)
        // assert_raises(ValueError, np.vecdot, a, b)
        let b2: Tensor<i32, _> = rt::asarray((7, &device));
        assert!(rt::vecdot_f(&a, &b2, None).is_err());

        // Broadcast should fail
        // a = np.arange(2).reshape((2, 1, 1))
        // b = np.arange(3).reshape((3, 1, 1))
        // assert_raises(ValueError, np.vecdot, a, b)
        let a2 = rt::arange((2, &device)).into_shape([2, 1, 1]);
        let b3 = rt::arange((3, &device)).into_shape([3, 1, 1]);
        assert!(rt::vecdot_f(&a2, &b3, None).is_err());
    }

    #[test]
    fn test_vecdot_complex() {
        // NumPy v2.5.2, _core/tests/test_ufunc.py, TestUfunc::test_vecdot_matvec_vecmat_complex
        // (line 875)
        crate::specify_test!("test_vecdot_complex");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        use num::complex::{c64, Complex};

        // arr1 = np.array([1, 2j, 3])
        // arr2 = np.array([1, 2, 3])
        // np.vecdot conjugates the first argument (Frobenius inner product):
        //   conj(arr1) . arr2 = 1*1 + conj(2j)*2 + 3*3 = 1 + (-2j)*2 + 9 = 10 - 4j
        let arr1: Tensor<Complex<f64>, _> = rt::asarray((vec![c64(1.0, 0.0), c64(0.0, 2.0), c64(3.0, 0.0)], &device));
        let arr2: Tensor<Complex<f64>, _> = rt::asarray((vec![c64(1.0, 0.0), c64(2.0, 0.0), c64(3.0, 0.0)], &device));

        // Reshape to (3,) for basic test
        let a = arr1.clone();
        let b = arr2.clone();
        let result = rt::vecdot(&a, &b, None);
        let expected: Tensor<Complex<f64>, _> = rt::asarray((c64(10.0, -4.0), &device));
        assert!(rt::allclose(&result, &expected, None));

        // Test with different shapes
        // actual1 = ufunc(arr1.reshape(shape1), arr2.reshape(shape2))
        // where shape1 = (3,), shape2 = (1, 3)
        let a2 = arr1.clone();
        let b2 = arr2.clone().into_shape([1, 3]);
        let result2 = rt::vecdot(&a2, &b2, None);
        // Result shape should be (1,) broadcasted from scalar
        assert_eq!(result2.ndim(), 1);
    }
}

#[cfg(test)]
mod custom_vecdot {
    use super::*;
    static FUNC: &str = "custom_vecdot";

    #[test]
    fn test_vecdot_empty() {
        crate::specify_test!("test_vecdot_empty");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // Empty arrays should produce empty result
        let a: Tensor<i32, _> = rt::zeros(([0], &device));
        let b: Tensor<i32, _> = rt::zeros(([0], &device));
        let result = rt::vecdot(&a, &b, None);

        // Sum of empty is 0
        assert_eq!(result.to_scalar(), 0);
        assert_eq!(result.stride(), &[][..]);

        let a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let result = rt::vecdot(&a, &b, None);
        let expected: Tensor<i32, _> = rt::zeros(([2], &device));
        assert_equal(&result, &expected, None);

        // A broadcast empty contraction has a dense, non-broadcast fresh result.
        let a: Tensor<i32, _> = rt::zeros(([2, 1, 0], &device));
        let b: Tensor<i32, _> = rt::zeros(([1, 3, 0], &device));
        let result = rt::vecdot(&a, &b, None);
        let expected: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        assert_equal(&result, &expected, None);
        assert_eq!(result.stride(), &[3, 1]);

        // No logical output is a no-op, not an error.
        let a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let result = rt::vecdot(&a, &b, None);
        assert_eq!(result.shape(), &[0][..]);
    }

    #[test]
    fn test_vecdot_from_empty() {
        crate::specify_test!("test_vecdot_from_empty");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<i32, _> = rt::zeros(([0], &device));
        let b: Tensor<i32, _> = rt::zeros(([0], &device));
        let mut scalar: Tensor<i32, _> = rt::asarray((42, &device));
        rt::vecdot_from(&mut scalar, &a, &b, None);
        assert_eq!(scalar.to_scalar(), 0);

        let a: Tensor<i32, _> = rt::zeros(([2, 3, 0], &device));
        let b: Tensor<i32, _> = rt::zeros(([2, 3, 0], &device));
        let mut storage: Tensor<i32, _> =
            rt::tensor_from_nested!([[7, 7, 7, 7, 7], [7, 7, 7, 7, 7], [7, 7, 7, 7, 7]], &device);
        {
            let mut c = storage.i_mut((slice!(1, None), slice!(1, 4)));
            assert_eq!(c.stride(), &[5, 1]);
            assert_eq!(c.layout().offset(), 6);
            rt::vecdot_from(&mut c, &a, &b, None);
            let expected: Tensor<i32, _> = rt::zeros(([2, 3], &device));
            assert_equal(&c, &expected, None);
        }
        let expected = [7, 7, 7, 7, 7, 7, 0, 0, 0, 7, 7, 0, 0, 0, 7];
        for (idx, &want) in expected.iter().enumerate() {
            assert_eq!(storage.get_index([idx / 5, idx % 5]), want, "storage element {idx}");
        }

        // An empty output must not touch the surrounding storage.
        let a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let mut storage: Tensor<i32, _> = rt::asarray((vec![7; 4], &device));
        {
            let mut c = storage.i_mut(1..1);
            rt::vecdot_from(&mut c, &a, &b, None);
            assert_eq!(c.shape(), &[0][..]);
        }
        assert_eq!(storage.to_vec(), vec![7; 4]);
    }

    #[test]
    fn test_vecdot_same_axes_shorthand() {
        crate::specify_test!("test_vecdot_same_axes_shorthand");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // `axes` is shorthand for `(axes, axes)`: the same axes in both inputs.
        let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);
        let shorthand = rt::vecdot(&a, &b, [0, 1]);
        let explicit = rt::vecdot(&a, &b, ([0, 1], [0, 1]));
        assert_equal(&shorthand, &explicit, None);
        assert_eq!(shorthand.to_scalar(), 70);

        // same-axes on the last axis of 2-D arrays matches the default (-1)
        assert_equal(rt::vecdot(&a, &b, [1]), rt::vecdot(&a, &b, None), None);
    }
}
