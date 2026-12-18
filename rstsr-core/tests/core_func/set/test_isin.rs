//! Set tests: NumPy-cited isin (TestSetOps) + custom isin cells.

#[allow(unused_imports)]
use crate::test_utils::*;
#[allow(unused_imports)]
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod numpy_isin {
    use super::*;
    static FUNC: &str = "numpy_isin";

    #[test]
    fn test_isin() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestSetOps::test_isin (L218)
        // multidimensional arrays in both arguments; empty-array cases.
        crate::specify_test!("test_isin");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((24, &device)).into_shape([2, 3, 4]);
        let b = rt::tensor_from_nested!([[10, 20, 30], [0, 1, 3], [11, 22, 33]], &device);
        let out = rt::isin(&a, &b, false);
        assert_eq!(out.shape(), &[2, 3, 4]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![
            true, true, false, true, false, false, false, false, false, false, true, true, false, false, false, false,
            false, false, false, false, true, false, true, false
        ]);

        // empty x1 / empty x2 give all-false
        let empty: Tensor<i32, _> = rt::zeros(([0], &device));
        let ar = rt::tensor_from_nested!([10, 20, 30], &device);
        assert_eq!(rt::isin(&empty, &ar, false).shape(), &[0]);
        assert_eq!(rt::isin(&ar, &empty, false).to_vec(), vec![false, false, false]);
    }

    #[test]
    fn test_isin_invert() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestSetOps::test_isin_invert (L347)
        crate::specify_test!("test_isin_invert");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([5, 4, 5, 3, 4, 4, 3, 4, 3, 5, 2, 1, 5, 5], &device);
        let b = rt::tensor_from_nested!([2, 3, 4], &device);
        let normal = rt::isin(&a, &b, false).to_vec();
        let inverted = rt::isin(&a, &b, true).to_vec();
        assert_eq!(normal, vec![
            false, true, false, true, true, true, true, true, true, false, true, false, false, false
        ]);
        assert_eq!(inverted, normal.iter().map(|x| !x).collect::<Vec<_>>());
    }

    #[test]
    fn test_isin_boolean() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestSetOps::test_isin_boolean (L384)
        crate::specify_test!("test_isin_boolean");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([true, false], &device);
        let b = rt::tensor_from_nested!([false, false, false], &device);
        assert_eq!(rt::isin(&a, &b, false).to_vec(), vec![false, true]);
        assert_eq!(rt::isin(&a, &b, true).to_vec(), vec![true, false]);
    }

    #[test]
    fn test_isin_errors() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestSetOps::test_isin_errors (L539)
        // The `kind=` error cases are N/A (rstsr isin has no `kind`); the
        // non-error overflow case (kind=None -> sort path) transfers. This
        // NumPy partial cell is not backend/direct validation-error coverage.
        crate::specify_test!("test_isin_errors");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let ar1 = rt::tensor_from_nested!([-1, 2, 3, 4, 5], &device);
        let ar2 = rt::tensor_from_nested!([-1, i32::MAX], &device);
        assert_eq!(rt::isin(&ar1, &ar2, false).to_vec(), vec![true, false, false, false, false]);
    }
}

#[cfg(test)]
mod custom_isin {
    use super::*;
    use num::Complex;
    static FUNC: &str = "custom_isin";

    #[test]
    fn test_isin_basic() {
        crate::specify_test!("test_isin_basic");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 2, 3, 4], &device);
        let b = rt::tensor_from_nested!([2, 4], &device);
        assert_eq!(rt::isin(&a, &b, false).to_vec(), vec![false, true, false, true]);
    }

    #[test]
    fn test_isin_invert() {
        crate::specify_test!("test_isin_invert");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 2, 3, 4], &device);
        let b = rt::tensor_from_nested!([2, 4], &device);
        assert_eq!(rt::isin(&a, &b, true).to_vec(), vec![true, false, true, false]);
    }

    #[test]
    fn test_isin_shape_of_x1() {
        // output has x1's shape; x2 may be any shape and is never broadcast
        crate::specify_test!("test_isin_shape_of_x1");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = rt::tensor_from_nested!([[1, 3, 5]], &device);
        let out = rt::isin(&a, &b, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![false, true, false, true, false, true]);

        // 2-D x2 with a shape that mismatches x1 (no broadcasting): output is still x1's shape
        let b2 = rt::tensor_from_nested!([[1, 5], [4, 99]], &device); // [2, 2]
        let out = rt::isin(&a, &b2, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![false, true, false, false, true, true]);

        // 3-D x2 with shape mismatch: output is still x1's shape
        let b3 = rt::tensor_from_nested!([[[1, 5], [4, 99]], [[2, 0], [6, 7]]], &device); // [2, 2, 2]
        let out = rt::isin(&a, &b3, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![true, true, true, false, true, true]);

        // 0-D x2 is a one-element set; output is still x1's shape
        let b0: Tensor<i32, _> = rt::full(([], 3, &device));
        assert_eq!(b0.shape().as_slice(), &[] as &[usize]);
        let out = rt::isin(&a, &b0, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![false, false, false, true, false, false]);

        // 0-D x1 with 2-D x2: output is [], membership of the single key
        let a0_hit: Tensor<i32, _> = rt::full(([], 1, &device));
        let out = rt::isin(&a0_hit, &b2, false); // b2 contains 1
        assert_eq!(out.shape().as_slice(), &[] as &[usize]);
        assert!(out.to_scalar());
        assert!(!rt::isin(&a0_hit, &b2, true).to_scalar());
        let a0_miss: Tensor<i32, _> = rt::full(([], 3, &device));
        let out = rt::isin(&a0_miss, &b2, false);
        assert_eq!(out.shape().as_slice(), &[] as &[usize]);
        assert!(!out.to_scalar());
        assert!(rt::isin(&a0_miss, &b2, true).to_scalar());

        // 1-D x1 with 2-D x2: output keeps x1's shape (no broadcast to x2's shape)
        let a1 = rt::arange((5, &device)); // [0, 1, 2, 3, 4]
        let out = rt::isin(&a1, &b2, false); // b2 set {1, 4, 5, 99}
        assert_eq!(out.shape(), &[5]);
        assert_eq!(out.to_vec(), vec![false, true, false, false, true]);
    }

    #[test]
    fn test_isin_nan_membership() {
        // membership is value equality: NaN is never a member (NumPy:
        // isin([nan], [nan]) is [false]), including complex NaN-bearing keys
        crate::specify_test!("test_isin_nan_membership");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([f64::NAN, 1.0, f64::NAN], &device);
        let b = rt::tensor_from_nested!([f64::NAN, 1.0], &device);
        let out = rt::isin(&a, &b, false);
        assert_eq!(out.to_vec(), vec![false, true, false]);

        let c1 = rt::asarray((vec![num::Complex::new(0.0_f64, f64::NAN)], &device));
        let c2 = rt::asarray((vec![num::Complex::new(1.0_f64, 0.0), num::Complex::new(2.0, f64::NAN)], &device));
        let out = rt::isin(&c1, &c2, false);
        assert_eq!(out.to_vec(), vec![false]);

        // invert flips the NaN verdict to true
        let out = rt::isin(&a, &b, true);
        assert_eq!(out.to_vec(), vec![true, false, true]);

        // ±0, ±inf, subnormals, qNaN and sNaN (no trap), duplicate NaNs in x2
        let min_sub = f64::from_bits(1);
        let qnan = f64::from_bits(0x7ff8_0000_0000_0001);
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        let x1 =
            rt::asarray((vec![f64::NEG_INFINITY, -0.0, 0.0, -min_sub, min_sub, f64::INFINITY, qnan, snan], &device));
        let x2 = rt::asarray((vec![f64::INFINITY, 0.0, min_sub, qnan, qnan, f64::NAN], &device));
        assert_eq!(rt::isin(&x1, &x2, false).to_vec(), vec![false, true, true, false, true, true, false, false]);
        assert_eq!(rt::isin(&x1, &x2, true).to_vec(), vec![true, false, false, true, false, false, true, true]);

        // reverse signed-zero and infinity directions: x2 holds -0.0 and -inf
        let x2_neg = rt::asarray((vec![-0.0_f64, f64::NEG_INFINITY], &device));
        assert_eq!(rt::isin(&x1, &x2_neg, false).to_vec(), vec![true, true, true, false, false, false, false, false]);

        // NaN keys against empty x2: never members; invert flips every verdict
        let empty: Tensor<f64, _> = rt::zeros(([0], &device));
        let nan_keys = rt::asarray((vec![f64::NAN, snan, qnan, 1.0, 0.0], &device));
        assert_eq!(rt::isin(&nan_keys, &empty, false).to_vec(), vec![false, false, false, false, false]);
        assert_eq!(rt::isin(&nan_keys, &empty, true).to_vec(), vec![true, true, true, true, true]);
    }

    #[test]
    fn test_isin_duplicates_in_x2() {
        // duplicated x2 entries are fine; membership is a set question
        crate::specify_test!("test_isin_duplicates_in_x2");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 2, 3], &device);
        let b = rt::tensor_from_nested!([2, 2, 2], &device);
        let out = rt::isin(&a, &b, false);
        assert_eq!(out.to_vec(), vec![false, true, false]);

        // duplicate NaNs in x2 remain non-members
        let a_nan = rt::asarray((vec![f64::NAN, 1.0], &device));
        let b_nan = rt::asarray((vec![f64::NAN, f64::NAN, 1.0, 1.0], &device));
        assert_eq!(rt::isin(&a_nan, &b_nan, false).to_vec(), vec![false, true]);
    }

    #[test]
    fn test_isin_special_floats() {
        // IEEE value equality: signed zeros match across signs, infinities only
        // same-sign, subnormals compare by value, and qNaN/sNaN never match (no trap).
        crate::specify_test!("test_isin_special_floats");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        macro_rules! check_specials {
            ($ty:ty, $device:expr, $qnan:expr, $snan:expr, $max_sub_bits:expr) => {{
                let min_sub = <$ty>::from_bits(1);
                let max_sub = <$ty>::from_bits($max_sub_bits);
                let neg_min_sub = -min_sub;
                let min_pos = <$ty>::MIN_POSITIVE;
                let qnan: $ty = $qnan;
                let snan: $ty = $snan;
                let inf = <$ty>::INFINITY;
                let ninf = <$ty>::NEG_INFINITY;
                let zero: $ty = 0.0;
                let neg_zero: $ty = -0.0;
                let one: $ty = 1.0;
                let two: $ty = 2.0;
                let neg_one: $ty = -1.0;
                let neg_two: $ty = -2.0;

                // ±0 cross-membership: x2 holds +0, x1 probes both signed zeros.
                let z1 = rt::asarray((vec![neg_zero, zero, one], $device));
                let z2 = rt::asarray((vec![zero, two], $device));
                assert_eq!(rt::isin(&z1, &z2, false).to_vec(), vec![true, true, false]);
                assert_eq!(rt::isin(&z1, &z2, true).to_vec(), vec![false, false, true]);
                // reverse direction: x2 holds -0, x1 probes +0 as well.
                let z2n = rt::asarray((vec![neg_zero], $device));
                assert_eq!(rt::isin(&z1, &z2n, false).to_vec(), vec![true, true, false]);
                assert_eq!(rt::isin(&z1, &z2n, true).to_vec(), vec![false, false, true]);

                // ±inf, normals, subnormals, MIN_POSITIVE, MAX/MIN, qNaN and sNaN;
                // x2 holds +inf only and duplicate NaNs.
                let x1 = rt::asarray((
                    vec![
                        ninf,
                        neg_two,
                        neg_min_sub,
                        -min_pos,
                        neg_zero,
                        zero,
                        min_sub,
                        min_pos,
                        max_sub,
                        two,
                        <$ty>::MAX,
                        <$ty>::MIN,
                        inf,
                        qnan,
                        snan,
                    ],
                    $device,
                ));
                let x2 = rt::asarray((
                    vec![inf, neg_one, neg_min_sub, min_pos, zero, min_sub, <$ty>::MAX, <$ty>::MIN, qnan, qnan],
                    $device,
                ));
                let expected = vec![
                    false, // -inf: opposite-sign inf is not a member
                    false, // -2.0
                    true,  // negative subnormal
                    false, // -MIN_POSITIVE
                    true,  // -0.0 == +0.0
                    true,  // +0.0
                    true,  // positive subnormal
                    true,  // MIN_POSITIVE
                    false, // largest subnormal differs from MIN_POSITIVE
                    false, // 2.0
                    true,  // MAX
                    true,  // MIN
                    true,  // +inf: same-sign inf is a member
                    false, // qNaN never matches, even with duplicate NaNs in x2
                    false, // sNaN never matches, no trap
                ];
                assert_eq!(rt::isin(&x1, &x2, false).to_vec(), expected);
                let inverted: Vec<bool> = expected.iter().map(|v| !v).collect();
                assert_eq!(rt::isin(&x1, &x2, true).to_vec(), inverted);

                // x2 holds -inf only: -inf is a member, +inf is not.
                let x2_ninf = rt::asarray((vec![ninf, qnan, snan], $device));
                let keys_inf = rt::asarray((vec![ninf, inf, zero, qnan, snan], $device));
                assert_eq!(rt::isin(&keys_inf, &x2_ninf, false).to_vec(), vec![true, false, false, false, false]);
                assert_eq!(rt::isin(&keys_inf, &x2_ninf, true).to_vec(), vec![false, true, true, true, true]);

                // NaN keys against empty x2: never members, invert flips them.
                let empty: Tensor<$ty, _> = rt::zeros(([0], $device));
                let nan_keys = rt::asarray((vec![qnan, snan, one], $device));
                assert_eq!(rt::isin(&nan_keys, &empty, false).to_vec(), vec![false, false, false]);
                assert_eq!(rt::isin(&nan_keys, &empty, true).to_vec(), vec![true, true, true]);

                // 2-D x1/x2: shape is x1's shape; specials behave the same.
                let x1_2d = rt::asarray((vec![snan, one, neg_zero, inf], $device)).into_shape([2, 2]);
                let x2_2d = rt::asarray((vec![one, qnan], $device)).into_shape([2, 1]);
                let out = rt::isin(&x1_2d, &x2_2d, false);
                assert_eq!(out.shape(), &[2, 2]);
                assert_eq!(out.reshape([-1]).to_vec(), vec![false, true, false, false]);
                assert_eq!(rt::isin(&x1_2d, &x2_2d, true).reshape([-1]).to_vec(), vec![true, false, true, true]);
            }};
        }
        check_specials!(f32, &device, f32::from_bits(0x7fc0_0001), f32::from_bits(0x7f80_0001), 0x007f_ffff_u32);
        check_specials!(
            f64,
            &device,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0x7ff0_0000_0000_0001),
            0x000f_ffff_ffff_ffff_u64
        );
    }

    #[test]
    fn test_isin_complex_membership() {
        // Complex membership is componentwise IEEE equality; any NaN component
        // makes the value NaN-bearing, which never matches anything.
        crate::specify_test!("test_isin_complex_membership");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        macro_rules! check_complex {
            ($ty:ty, $device:expr) => {{
                let c = |re: $ty, im: $ty| Complex::new(re, im);
                let inf = <$ty>::INFINITY;
                let ninf = <$ty>::NEG_INFINITY;
                let nan = <$ty>::NAN;
                let zero: $ty = 0.0;
                let neg_zero: $ty = -0.0;

                let x1 = rt::asarray((
                    vec![
                        c(1.0, 2.0),           // true (finite, duplicated in x2)
                        c(1.0, 2.0),           // true (duplicate key)
                        c(2.0, 1.0),           // false (components swapped)
                        c(neg_zero, zero),     // true (signed-zero components)
                        c(zero, neg_zero),     // true
                        c(neg_zero, neg_zero), // true
                        c(inf, zero),          // true
                        c(inf, neg_zero),      // true (imag signed zero)
                        c(ninf, zero),         // false (opposite-sign real infinity)
                        c(zero, ninf),         // true
                        c(zero, inf),          // false (opposite-sign imag infinity)
                        c(1.0, nan),           // false: NaN-bearing key vs NaN-bearing x2
                        c(nan, 2.0),           // false
                        c(nan, nan),           // false
                        c(1.0, 3.0),           // false: finite key vs NaN-bearing x2 entry
                        c(3.0, 2.0),           // false: finite key vs NaN-bearing x2 entry
                        c(3.0, zero),          // false: finite value not present
                    ],
                    $device,
                ));
                let x2 = rt::asarray((
                    vec![
                        c(1.0, 2.0),
                        c(1.0, 2.0),       // duplicate
                        c(zero, zero),     // +0 +0i
                        c(zero, neg_zero), // +0 -0i (equal to 0+0i)
                        c(inf, zero),
                        c(zero, ninf),
                        c(1.0, nan), // NaN-bearing x2 entry
                        c(nan, 2.0), // NaN-bearing x2 entry
                        c(nan, nan), // NaN-bearing x2 entry
                    ],
                    $device,
                ));
                let expected = vec![
                    true, true, false, true, true, true, true, true, false, true, false, false, false, false, false,
                    false, false,
                ];
                assert_eq!(rt::isin(&x1, &x2, false).to_vec(), expected);
                let inverted: Vec<bool> = expected.iter().map(|v| !v).collect();
                assert_eq!(rt::isin(&x1, &x2, true).to_vec(), inverted);

                // NaN-bearing keys against finite-only x2: finite keys match,
                // real-NaN / imag-NaN / both-NaN keys never match.
                let x1_nan = rt::asarray((
                    vec![c(1.0, 2.0), c(zero, zero), c(1.0, nan), c(nan, 2.0), c(nan, nan), c(inf, zero)],
                    $device,
                ));
                let x2_fin = rt::asarray((vec![c(1.0, 2.0), c(zero, zero), c(inf, zero)], $device));
                let expected_nan = vec![true, true, false, false, false, true];
                assert_eq!(rt::isin(&x1_nan, &x2_fin, false).to_vec(), expected_nan);
                let inverted_nan: Vec<bool> = expected_nan.iter().map(|v| !v).collect();
                assert_eq!(rt::isin(&x1_nan, &x2_fin, true).to_vec(), inverted_nan);
            }};
        }
        check_complex!(f32, &device);
        check_complex!(f64, &device);
    }

    #[test]
    fn test_isin_layouts_and_empty() {
        // 0-D, arbitrary public-view layouts, alias/overlap and feasible empty
        // shapes; shapes are independent (no broadcast) and x2 may have any rank.
        crate::specify_test!("test_isin_layouts_and_empty");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        fn oracle(x1: &[i32], x2: &[i32]) -> Vec<bool> {
            x1.iter().map(|v| x2.contains(v)).collect()
        }
        fn invert(bools: &[bool]) -> Vec<bool> {
            bools.iter().map(|b| !b).collect()
        }

        // --- 0-D x1, 0-D x2 and both 0-D ---
        let scalar_3: Tensor<i32, _> = rt::full(([], 3, &device));
        let scalar_5: Tensor<i32, _> = rt::full(([], 5, &device));
        let set_1d = rt::tensor_from_nested!([2, 3, 4], &device);

        let out = rt::isin(&scalar_3, &set_1d, false);
        assert_eq!(out.shape().as_slice(), &[] as &[usize]);
        assert!(out.to_scalar());
        assert!(!rt::isin(&scalar_3, &set_1d, true).to_scalar());

        let out = rt::isin(&set_1d, &scalar_3, false);
        assert_eq!(out.shape(), &[3]);
        assert_eq!(out.to_vec(), vec![false, true, false]);
        assert_eq!(rt::isin(&set_1d, &scalar_3, true).to_vec(), vec![true, false, true]);

        assert!(rt::isin(&scalar_3, &scalar_3, false).to_scalar());
        assert!(!rt::isin(&scalar_3, &scalar_3, true).to_scalar());
        assert!(!rt::isin(&scalar_3, &scalar_5, false).to_scalar());
        assert!(rt::isin(&scalar_3, &scalar_5, true).to_scalar());

        // --- scalar-indexed 0-D views with nonzero offset ---
        let base_vec = rt::tensor_from_nested!([1, 3, 5, 7], &device);
        let view_5 = base_vec.i((2,));
        assert_eq!(view_5.shape().as_slice(), &[] as &[usize]);
        assert_eq!(view_5.layout().offset(), 2);
        let out = rt::isin(&view_5, &set_1d, false); // set {2, 3, 4}
        assert_eq!(out.shape().as_slice(), &[] as &[usize]);
        assert!(!out.to_scalar());
        assert!(rt::isin(&view_5, &set_1d, true).to_scalar());
        let set_hit = rt::tensor_from_nested!([4, 5, 6], &device);
        assert!(rt::isin(&view_5, &set_hit, false).to_scalar());
        let x1 = rt::tensor_from_nested!([3, 5, 5, 6], &device);
        let out = rt::isin(&x1, &view_5, false);
        assert_eq!(out.to_vec(), vec![false, true, true, false]);
        assert_eq!(rt::isin(&x1, &view_5, true).to_vec(), vec![true, false, false, true]);

        // --- transposed views for x1 and x2 ---
        let base = rt::arange((12, &device)).into_shape([3, 4]);
        let x1_t = base.t(); // shape [4, 3], strides [1, 4]
        assert_eq!(x1_t.shape(), &[4, 3]);
        assert_eq!(x1_t.layout().stride().as_slice(), &[1, 4]);
        let x1_logical = [0_i32, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11];
        let x2_vals = [4_i32, 8, 11, 99, 4];
        let x2 = rt::asarray((vec![4_i32, 8, 11, 99, 4], &device));
        let expected = oracle(&x1_logical, &x2_vals);
        let out = rt::isin(&x1_t, &x2, false);
        assert_eq!(out.shape(), &[4, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), expected);
        assert_eq!(rt::isin(&x1_t, &x2, true).reshape([-1]).to_vec(), invert(&expected));

        let x2_t = base.t(); // transposed x2 as the set: {0..11}
        let x1_probe = rt::tensor_from_nested!([11, 12, 0, 5], &device);
        assert_eq!(rt::isin(&x1_probe, &x2_t, false).to_vec(), vec![true, false, true, true]);

        // --- flipped (negative-stride) views for x1 and x2 ---
        let base2 = rt::tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device);
        let flipped = base2.flip(1); // [[3 2 1] [6 5 4]], strides [3, -1], offset 2
        assert_eq!(flipped.shape(), &[2, 3]);
        assert_eq!(flipped.layout().stride().as_slice(), &[3, -1]);
        assert_eq!(flipped.layout().offset(), 2);
        let x1_flip_logical = [3_i32, 2, 1, 6, 5, 4];
        let x2_flip = rt::tensor_from_nested!([7, 2, 6], &device);
        let expected = oracle(&x1_flip_logical, &[7, 2, 6]);
        let out = rt::isin(&flipped, &x2_flip, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), expected);
        assert_eq!(rt::isin(&flipped, &x2_flip, true).reshape([-1]).to_vec(), invert(&expected));

        // flipped x2 as the set: values {1..6}
        let x1_probe = rt::tensor_from_nested!([1, 6, 7, 0], &device);
        assert_eq!(rt::isin(&x1_probe, &flipped, false).to_vec(), vec![true, true, false, false]);

        // --- 1-D stepped and negative-stride views ---
        let base3 = rt::arange((10, &device));
        let stepped = base3.i((slice!(1, 9, 2),)); // [1, 3, 5, 7], offset 1, stride 2
        assert_eq!(stepped.shape(), &[4]);
        assert_eq!(stepped.layout().stride().as_slice(), &[2]);
        assert_eq!(stepped.layout().offset(), 1);
        let x2_step = rt::tensor_from_nested!([7, 5, 0], &device);
        let expected = oracle(&[1_i32, 3, 5, 7], &[7, 5, 0]);
        assert_eq!(rt::isin(&stepped, &x2_step, false).to_vec(), expected);
        assert_eq!(rt::isin(&stepped, &x2_step, true).to_vec(), invert(&expected));

        let rev = base3.i((slice!(None, None, -2),)); // [9, 7, 5, 3, 1], offset 9, stride -2
        assert_eq!(rev.shape(), &[5]);
        assert_eq!(rev.layout().stride().as_slice(), &[-2]);
        assert_eq!(rev.layout().offset(), 9);
        let x2_rev = rt::tensor_from_nested!([9, 3, 0], &device);
        let expected = oracle(&[9_i32, 7, 5, 3, 1], &[9, 3, 0]);
        assert_eq!(rt::isin(&rev, &x2_rev, false).to_vec(), expected);
        assert_eq!(rt::isin(&rev, &x2_rev, true).to_vec(), invert(&expected));

        // --- 2-D offset/step slice views for x1 and x2 ---
        let base4 = rt::arange((12, &device)).into_shape([3, 4]);
        let view = base4.i((slice!(1, None), slice!(0, None, 2))); // [[4, 6], [8, 10]]
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view.layout().stride().as_slice(), &[4, 2]);
        assert_eq!(view.layout().offset(), 4);
        let view_logical = [4_i32, 6, 8, 10];
        let x2_view = rt::tensor_from_nested!([10, 4, 99], &device);
        let expected = oracle(&view_logical, &[10, 4, 99]);
        let out = rt::isin(&view, &x2_view, false);
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), expected);
        assert_eq!(rt::isin(&view, &x2_view, true).reshape([-1]).to_vec(), invert(&expected));

        let x1_probe = rt::tensor_from_nested!([4, 5, 7, 10, 11], &device);
        assert_eq!(rt::isin(&x1_probe, &view, false).to_vec(), vec![true, false, false, true, false]);

        // --- broadcast (stride-0) views for x1 and x2 ---
        let col = rt::tensor_from_nested!([[1], [2], [3]], &device).into_dyn();
        let bcast = rt::broadcast_to(&col, vec![3, 2]); // [[1 1] [2 2] [3 3]]
        assert_eq!(bcast.shape(), &[3, 2]);
        assert_eq!(bcast.layout().stride()[1], 0);
        let x2_b = rt::tensor_from_nested!([2, 5], &device);
        let expected = oracle(&[1_i32, 1, 2, 2, 3, 3], &[2, 5]);
        let out = rt::isin(&bcast, &x2_b, false);
        assert_eq!(out.shape(), &[3, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), expected);
        assert_eq!(rt::isin(&bcast, &x2_b, true).reshape([-1]).to_vec(), invert(&expected));

        let x1_probe = rt::tensor_from_nested!([3, 4, 1, 0], &device);
        assert_eq!(rt::isin(&x1_probe, &bcast, false).to_vec(), vec![true, false, true, false]);

        // --- alias and overlapping views ---
        let same = rt::tensor_from_nested!([1, 2, 3], &device);
        assert_eq!(rt::isin(&same, &same, false).to_vec(), vec![true, true, true]);
        assert_eq!(rt::isin(&same, &same, true).to_vec(), vec![false, false, false]);

        let base5 = rt::tensor_from_nested!([0, 1, 2, 3, 4], &device);
        let x1_ov = base5.i(slice!(0, 4)); // [0, 1, 2, 3]
        let x2_ov = base5.i(slice!(1, 5)); // [1, 2, 3, 4]
        assert_eq!(rt::isin(&x1_ov, &x2_ov, false).to_vec(), vec![false, true, true, true]);
        assert_eq!(rt::isin(&x1_ov, &x2_ov, true).to_vec(), vec![true, false, false, false]);

        // --- mismatched-shape and no-broadcast x2 (2-D/3-D x2) ---
        let x1_23 = rt::arange((6, &device)).into_shape([2, 3]); // [[0 1 2] [3 4 5]]
        let x2_32 = rt::tensor_from_nested!([[5, 1], [0, 5], [2, 0]], &device); // [3, 2]
        let expected = oracle(&[0_i32, 1, 2, 3, 4, 5], &[5, 1, 0, 5, 2, 0]);
        let out = rt::isin(&x1_23, &x2_32, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), expected);
        assert_eq!(rt::isin(&x1_23, &x2_32, true).reshape([-1]).to_vec(), invert(&expected));

        let x2_3d = rt::tensor_from_nested!([[[2, 4], [0, 6]], [[8, 10], [1, 3]]], &device); // [2, 2, 2]
        let expected = oracle(&[0_i32, 1, 2, 3, 4, 5], &[2, 4, 0, 6, 8, 10, 1, 3]);
        let out = rt::isin(&x1_23, &x2_3d, false);
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), expected);

        let x1_5 = rt::arange((5, &device)); // [0..4]
        let x2_22 = rt::tensor_from_nested!([[0, 2], [4, 4]], &device);
        let expected = oracle(&[0_i32, 1, 2, 3, 4], &[0, 2, 4, 4]);
        let out = rt::isin(&x1_5, &x2_22, false);
        assert_eq!(out.shape(), &[5]);
        assert_eq!(out.to_vec(), expected);

        // --- feasible empty shapes ---
        // Huge-empty shapes (e.g. [usize::MAX, 2, 0]) are covered by device tests:
        // shared tensors go through `Tensor::new_f`, which calls `Layout::size()`
        // and cannot wrap huge-empty layouts.
        let nonempty = rt::tensor_from_nested!([2, 4, 6], &device);

        // x1 empty + nonempty x2: output keeps x1's shape and has no elements.
        let e1: Tensor<i32, _> = rt::zeros(([0], &device));
        let out = rt::isin(&e1, &nonempty, false);
        assert_eq!(out.shape().as_slice(), &[0]);
        assert_eq!(out.to_vec(), Vec::<bool>::new());
        assert_eq!(out.layout().offset(), 0);
        let inv = rt::isin(&e1, &nonempty, true);
        assert_eq!(inv.shape().as_slice(), &[0]);
        assert_eq!(inv.to_vec(), Vec::<bool>::new());

        let empty_shapes: [IxD; 4] = [vec![0, 3], vec![3, 0], vec![0, 0], vec![2, 0, 3]];
        for shape in empty_shapes {
            let empty: Tensor<i32, _> = rt::zeros((shape.clone(), &device));
            let out = rt::isin(&empty, &nonempty, false);
            assert_eq!(out.shape().as_slice(), shape.as_slice());
            assert_eq!(out.layout().offset(), 0);
            assert_eq!(out.layout().size(), 0);
            let inv = rt::isin(&empty, &nonempty, true);
            assert_eq!(inv.shape().as_slice(), shape.as_slice());
            assert_eq!(inv.layout().offset(), 0);
            assert_eq!(inv.layout().size(), 0);
        }

        // x1 empty through an offset public view: shape is preserved.
        let base_empty = rt::arange((12, &device)).into_shape([3, 4]);
        let empty_off = base_empty.i((slice!(1, 2), slice!(0, 0))); // shape [1, 0], offset 4
        assert_eq!(empty_off.shape(), &[1, 0]);
        assert_eq!(empty_off.layout().offset(), 4);
        let out = rt::isin(&empty_off, &nonempty, false);
        assert_eq!(out.shape(), &[1, 0]);
        assert_eq!(out.layout().offset(), 0);
        assert_eq!(out.layout().size(), 0);

        // x2 empty + nonempty x1: all false / all true under invert.
        let x2_empty: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let x1_ne = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let out = rt::isin(&x1_ne, &x2_empty, false);
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![false; 4]);
        let inv = rt::isin(&x1_ne, &x2_empty, true);
        assert_eq!(inv.shape(), &[2, 2]);
        assert_eq!(inv.reshape([-1]).to_vec(), vec![true; 4]);

        // empty x2 through a public view: nonempty x1 still yields all false.
        let empty_x2_view = base_empty.i((slice!(0, 0), ..)); // shape [0, 4]
        assert_eq!(empty_x2_view.shape(), &[0, 4]);
        assert_eq!(rt::isin(&x1_ne, &empty_x2_view, false).reshape([-1]).to_vec(), vec![false; 4]);

        // both empty: shape comes from x1; still empty under invert.
        let x1_e: Tensor<i32, _> = rt::zeros(([0, 3], &device));
        let x2_e: Tensor<i32, _> = rt::zeros(([4, 0], &device));
        for invert_flag in [false, true] {
            let out = rt::isin(&x1_e, &x2_e, invert_flag);
            assert_eq!(out.shape(), &[0, 3]);
            assert_eq!(out.layout().offset(), 0);
            assert_eq!(out.layout().size(), 0);
        }
    }

    #[test]
    fn test_isin_dtype_sweep() {
        // 15 portable dtypes: bool, all integer widths incl. i64/isize and
        // u64/usize, f32/f64, Complex<f32>/Complex<f64>; half/bf16 are device-only.
        crate::specify_test!("test_isin_dtype_sweep");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        macro_rules! check_signed {
            ($ty:ty, $device:expr) => {{
                let x1 = rt::asarray((vec![<$ty>::MIN, -1, 0, 1, <$ty>::MAX, 7], $device));
                let x2 = rt::asarray((vec![<$ty>::MAX, 0, <$ty>::MIN, <$ty>::MAX, 5, 1], $device));
                let expected = vec![true, false, true, true, true, false];
                let out = rt::isin(&x1, &x2, false);
                assert_eq!(out.shape(), &[6]);
                assert_eq!(out.to_vec(), expected);
                let inv = rt::isin(&x1, &x2, true);
                assert_eq!(inv.to_vec(), expected.iter().map(|v| !v).collect::<Vec<_>>());
            }};
        }
        macro_rules! check_unsigned {
            ($ty:ty, $device:expr) => {{
                let x1 = rt::asarray((vec![<$ty>::MAX, 0, 1, 2, <$ty>::MAX - 1], $device));
                let x2 = rt::asarray((vec![<$ty>::MAX, 0, <$ty>::MAX, 1], $device));
                let expected = vec![true, true, true, false, false];
                let out = rt::isin(&x1, &x2, false);
                assert_eq!(out.shape(), &[5]);
                assert_eq!(out.to_vec(), expected);
                let inv = rt::isin(&x1, &x2, true);
                assert_eq!(inv.to_vec(), expected.iter().map(|v| !v).collect::<Vec<_>>());
            }};
        }

        // Signed integers, including the i64/isize alias pair.
        check_signed!(i8, &device);
        check_signed!(i16, &device);
        check_signed!(i32, &device);
        check_signed!(i64, &device);
        check_signed!(isize, &device);
        // Unsigned integers, including the u64/usize alias pair.
        check_unsigned!(u8, &device);
        check_unsigned!(u16, &device);
        check_unsigned!(u32, &device);
        check_unsigned!(u64, &device);
        check_unsigned!(usize, &device);

        // bool: both directions and invert.
        let x1_b = rt::asarray((vec![true, false, true], &device));
        let x2_b = rt::asarray((vec![true, true], &device));
        assert_eq!(rt::isin(&x1_b, &x2_b, false).to_vec(), vec![true, false, true]);
        assert_eq!(rt::isin(&x1_b, &x2_b, true).to_vec(), vec![false, true, false]);
        let x2_bf = rt::asarray((vec![false, false], &device));
        assert_eq!(rt::isin(&x1_b, &x2_bf, false).to_vec(), vec![false, true, false]);
        assert_eq!(rt::isin(&x1_b, &x2_bf, true).to_vec(), vec![true, false, true]);

        // f32 and f64: duplicates/unsorted x2, membership/non-membership, invert.
        let expected_f = vec![false, true, true, false, true];
        let x1_f32 = rt::asarray((vec![4.0_f32, 2.0, 9.0, -1.0, 2.0], &device));
        let x2_f32 = rt::asarray((vec![9.0_f32, 2.0, 9.0, 5.0], &device));
        assert_eq!(rt::isin(&x1_f32, &x2_f32, false).to_vec(), expected_f);
        assert_eq!(rt::isin(&x1_f32, &x2_f32, true).to_vec(), expected_f.iter().map(|v| !v).collect::<Vec<_>>());
        let x1_f64 = rt::asarray((vec![4.0_f64, 2.0, 9.0, -1.0, 2.0], &device));
        let x2_f64 = rt::asarray((vec![9.0_f64, 2.0, 9.0, 5.0], &device));
        assert_eq!(rt::isin(&x1_f64, &x2_f64, false).to_vec(), expected_f);
        assert_eq!(rt::isin(&x1_f64, &x2_f64, true).to_vec(), expected_f.iter().map(|v| !v).collect::<Vec<_>>());

        // Complex<f32> and Complex<f64>: finite membership and invert.
        let expected_c = vec![true, false, true, true];
        let x1_c32 = rt::asarray((
            vec![Complex::new(1.0_f32, 2.0), Complex::new(3.0, 4.0), Complex::new(1.0, 2.0), Complex::new(5.0, 6.0)],
            &device,
        ));
        let x2_c32 =
            rt::asarray((vec![Complex::new(5.0_f32, 6.0), Complex::new(1.0, 2.0), Complex::new(5.0, 6.0)], &device));
        assert_eq!(rt::isin(&x1_c32, &x2_c32, false).to_vec(), expected_c);
        assert_eq!(rt::isin(&x1_c32, &x2_c32, true).to_vec(), expected_c.iter().map(|v| !v).collect::<Vec<_>>());
        let x1_c64 = rt::asarray((
            vec![Complex::new(1.0_f64, 2.0), Complex::new(3.0, 4.0), Complex::new(1.0, 2.0), Complex::new(5.0, 6.0)],
            &device,
        ));
        let x2_c64 =
            rt::asarray((vec![Complex::new(5.0_f64, 6.0), Complex::new(1.0, 2.0), Complex::new(5.0, 6.0)], &device));
        assert_eq!(rt::isin(&x1_c64, &x2_c64, false).to_vec(), expected_c);
        assert_eq!(rt::isin(&x1_c64, &x2_c64, true).to_vec(), expected_c.iter().map(|v| !v).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod device_order {
    use super::*;
    static FUNC: &str = "device_order";

    #[test]
    fn test_isin_arrangement_col_major() {
        crate::specify_test!("test_isin_arrangement_col_major");

        // values are position-mapped (order-independent); the memory
        // arrangement of the output follows the device default order
        let mut device = TESTCFG.device.clone();
        device.set_default_order(ColMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]); // [[0 2 4], [1 3 5]]
        let b = rt::asarray((vec![2_i32, 3], &device));
        let out = rt::isin(&a, &b, false);
        assert_eq!(out.stride(), &[1, 2]);
        assert_eq!(out.layout().offset(), 0);
        // logical [[false, true, false], [false, true, false]]
        assert_eq!(format!("{out}"), "[[ false true false]\n [ false true false]]");
        // fresh output storage, not aliasing the inputs
        assert!(!core::ptr::addr_eq(out.as_ptr(), a.as_ptr()));
        assert!(!core::ptr::addr_eq(out.as_ptr(), b.as_ptr()));

        // RowMajor device: same logical values, C-contiguous output at offset 0
        let mut device_row = TESTCFG.device.clone();
        device_row.set_default_order(RowMajor);
        let a_row = rt::arange((6, &device_row)).into_shape([2, 3]); // [[0 1 2], [3 4 5]]
        let b_row = rt::asarray((vec![2_i32, 3], &device_row));
        let out_row = rt::isin(&a_row, &b_row, false);
        assert_eq!(out_row.stride(), &[3, 1]);
        assert_eq!(out_row.layout().offset(), 0);
        assert_eq!(format!("{out_row}"), "[[ false false true]\n [ true false false]]");
        assert!(!core::ptr::addr_eq(out_row.as_ptr(), a_row.as_ptr()));
        assert!(!core::ptr::addr_eq(out_row.as_ptr(), b_row.as_ptr()));
    }

    #[test]
    fn test_isin_output_layout() {
        // Output is fresh, offset 0, contiguous in the device's default order;
        // logical values are identical under RowMajor and ColMajor, and toggling
        // the default order changes only the physical arrangement.
        crate::specify_test!("test_isin_output_layout");

        macro_rules! check_order {
            ($device:expr, $order:expr, $stride_2d:expr, $c_contig:expr, $visit:expr) => {{
                let dev = $device;
                let want = [[false, false, true], [false, true, true]];
                let visit: Vec<bool> = $visit;

                let x1 = rt::tensor_from_nested!([[0_i32, 1, 2], [3, 4, 5]], dev);
                let x2 = rt::asarray((vec![5_i32, 2, 99, 4], dev));

                // 2-D [2, 3]: default-order contiguous strides, offset 0, fresh storage.
                let out = rt::isin(&x1, &x2, false);
                assert_eq!(out.shape().as_slice(), &[2, 3]);
                assert_eq!(out.layout().offset(), 0);
                assert_eq!(out.layout().stride().as_slice(), $stride_2d);
                let want_c = $c_contig;
                assert!(out.layout().c_contig() == want_c);
                assert!(out.layout().f_contig() != want_c);
                assert_eq!(out.reshape([-1]).to_vec(), visit);
                assert!(!core::ptr::addr_eq(out.as_ptr(), x1.as_ptr()));
                assert!(!core::ptr::addr_eq(out.as_ptr(), x2.as_ptr()));
                for (i, row) in want.iter().enumerate() {
                    for (j, &w) in row.iter().enumerate() {
                        assert_eq!(out.i((i, j)).to_scalar(), w);
                    }
                }

                // invert flips values and keeps the same layout and fresh storage.
                let inv = rt::isin(&x1, &x2, true);
                assert_eq!(inv.shape().as_slice(), &[2, 3]);
                assert_eq!(inv.layout().offset(), 0);
                assert_eq!(inv.layout().stride().as_slice(), $stride_2d);
                let visit_inv: Vec<bool> = visit.iter().map(|v| !v).collect();
                assert_eq!(inv.reshape([-1]).to_vec(), visit_inv);
                assert!(!core::ptr::addr_eq(inv.as_ptr(), x1.as_ptr()));
                assert!(!core::ptr::addr_eq(inv.as_ptr(), x2.as_ptr()));

                // empty x2 (m == 0): output keeps x1's shape and default-order layout.
                let x2_empty: Tensor<i32, _> = rt::zeros(([0], dev));
                let out_empty = rt::isin(&x1, &x2_empty, false);
                assert_eq!(out_empty.shape().as_slice(), &[2, 3]);
                assert_eq!(out_empty.layout().offset(), 0);
                assert_eq!(out_empty.layout().stride().as_slice(), $stride_2d);
                assert_eq!(out_empty.reshape([-1]).to_vec(), vec![false; 6]);
                assert_eq!(rt::isin(&x1, &x2_empty, true).reshape([-1]).to_vec(), vec![true; 6]);

                // 1-D: stride [1] under both orders; logical order equals visit order.
                let x1_1d = rt::tensor_from_nested!([0_i32, 2, 4], dev);
                let x2_1d = rt::tensor_from_nested!([9_i32, 4, 4], dev);
                let out1 = rt::isin(&x1_1d, &x2_1d, false);
                assert_eq!(out1.shape().as_slice(), &[3]);
                assert_eq!(out1.layout().offset(), 0);
                assert_eq!(out1.layout().stride().as_slice(), &[1]);
                assert!(out1.layout().c_contig() && out1.layout().f_contig());
                assert_eq!(out1.to_vec(), vec![false, false, true]);
                assert_eq!(rt::isin(&x1_1d, &x2_1d, true).to_vec(), vec![true, true, false]);
                assert!(!core::ptr::addr_eq(out1.as_ptr(), x1_1d.as_ptr()));

                // 0-D: one element, empty stride, offset 0.
                let x1_0d: Tensor<i32, _> = rt::full(([], 4, dev));
                let x2_0d: Tensor<i32, _> = rt::full(([], 4, dev));
                let x2_0d_miss: Tensor<i32, _> = rt::full(([], 7, dev));
                let out0 = rt::isin(&x1_0d, &x2_0d, false);
                assert_eq!(out0.shape().as_slice(), &[] as &[usize]);
                assert_eq!(out0.layout().offset(), 0);
                assert!(out0.layout().stride().is_empty());
                assert!(out0.to_scalar());
                assert!(!rt::isin(&x1_0d, &x2_0d, true).to_scalar());
                let out0_miss = rt::isin(&x1_0d, &x2_0d_miss, false);
                assert_eq!(out0_miss.shape().as_slice(), &[] as &[usize]);
                assert_eq!(out0_miss.layout().offset(), 0);
                assert!(out0_miss.layout().stride().is_empty());
                assert!(!out0_miss.to_scalar());
                assert!(rt::isin(&x1_0d, &x2_0d_miss, true).to_scalar());

                // empty shapes [0, 3] / [3, 0]: shape preserved, offset 0, strides
                // equal `shape.new_contig(None, order)` (all-zero for empty shapes).
                let x2_ne = rt::tensor_from_nested!([1_i32, 2], dev);
                let empty_shapes: [IxD; 2] = [vec![0, 3], vec![3, 0]];
                for shape in empty_shapes {
                    let x1_empty: Tensor<i32, _> = rt::zeros((shape.clone(), dev));
                    for invert_flag in [false, true] {
                        let out_e = rt::isin(&x1_empty, &x2_ne, invert_flag);
                        assert_eq!(out_e.shape().as_slice(), shape.as_slice());
                        assert_eq!(out_e.layout().offset(), 0);
                        let expected_layout = shape.new_contig(None, $order);
                        assert_eq!(out_e.layout().stride().as_slice(), expected_layout.stride().as_slice());
                        assert!(out_e.layout().stride().iter().all(|&s| s == 0));
                    }
                }
            }};
        }

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        check_order!(&device, RowMajor, &[3_isize, 1], true, vec![false, false, true, false, true, true]);
        device.set_default_order(ColMajor);
        check_order!(&device, ColMajor, &[1_isize, 2], false, vec![false, false, false, true, true, true]);
        device.set_default_order(RowMajor);
        check_order!(&device, RowMajor, &[3_isize, 1], true, vec![false, false, true, false, true, true]);
    }
}

#[cfg(test)]
mod associated_methods {
    use super::*;
    static FUNC: &str = "associated_methods";

    #[test]
    fn test_isin_associated_method() {
        // `x1.isin(x2, invert)` is the associated-method form of `rt::isin(x1, x2, invert)`
        crate::specify_test!("test_isin_associated_method");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1, 2, 3, 4], &device);
        let b = rt::tensor_from_nested!([2, 4], &device);
        assert_eq!(a.isin(&b, false).to_vec(), rt::isin(&a, &b, false).to_vec());
        assert_eq!(a.isin(&b, true).to_vec(), rt::isin(&a, &b, true).to_vec());

        let v = a.view();
        assert_eq!(v.isin(&b, false).to_vec(), vec![false, true, false, true]);
        assert!(a.isin_f(&b, false).is_ok());
    }
}
