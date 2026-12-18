//! Set tests: NumPy-cited unique_* (TestUnique) + custom unique cells.

#[allow(unused_imports)]
use crate::test_utils::*;
#[allow(unused_imports)]
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

/* #region shared naive helpers */

/// Coordinates in the device default-order visit sequence.
fn visit_coords(shape: &[usize], order: FlagOrder) -> Vec<Vec<usize>> {
    let n: usize = shape.iter().product();
    let rank = shape.len();
    let mut out = Vec::with_capacity(n);
    for lin in 0..n {
        let mut coords = vec![0usize; rank];
        let mut rem = lin;
        if order == RowMajor {
            for d in (0..rank).rev() {
                coords[d] = rem % shape[d];
                rem /= shape[d];
            }
        } else {
            for d in 0..rank {
                coords[d] = rem % shape[d];
                rem /= shape[d];
            }
        }
        out.push(coords);
    }
    out
}

fn row_major_index(coords: &[usize], shape: &[usize]) -> usize {
    let mut lin = 0usize;
    for (c, d) in coords.iter().zip(shape.iter()) {
        lin = lin * d + c;
    }
    lin
}

/// Arrange row-major logical values in a default-order contiguous memory buffer.
fn logical_to_memory<T: Clone>(logical: &[T], shape: &[usize], order: FlagOrder) -> Vec<T> {
    if logical.is_empty() {
        return Vec::new();
    }
    visit_coords(shape, order).into_iter().map(|coords| logical[row_major_index(&coords, shape)].clone()).collect()
}

/// First occurrence, inverse mapping (in visit order), and counts for known unique values.
fn expected_slot_mapping<T: PartialEq + Clone>(visit: &[T], values: &[T]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut indices = vec![usize::MAX; values.len()];
    let mut counts = vec![0usize; values.len()];
    let mut inverse = Vec::with_capacity(visit.len());
    for (pos, v) in visit.iter().enumerate() {
        let slot = values.iter().position(|x| x == v).expect("expected unique value missing from fixture");
        if indices[slot] == usize::MAX {
            indices[slot] = pos;
        }
        counts[slot] += 1;
        inverse.push(slot);
    }
    (indices, inverse, counts)
}

fn expected_orderable_i32(visit: &[i32]) -> (Vec<i32>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut values = visit.to_vec();
    values.sort_unstable();
    values.dedup();
    let (indices, inverse, counts) = expected_slot_mapping(visit, &values);
    (values, indices, inverse, counts)
}

fn expected_first_occurrence_clone<T: PartialEq + Clone>(visit: &[T]) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut values: Vec<T> = Vec::new();
    for v in visit {
        if !values.iter().any(|x| x == v) {
            values.push(v.clone());
        }
    }
    let (indices, inverse, counts) = expected_slot_mapping(visit, &values);
    (values, indices, inverse, counts)
}

/* #endregion */

#[cfg(test)]
mod numpy_unique {
    use super::*;
    use num::Complex;
    static FUNC: &str = "numpy_unique";

    #[test]
    fn test_unique_1d() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestUnique::test_unique_1d (L700)
        crate::specify_test!("test_unique_1d");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // a = [5, 7, 1, 2, 1, 5, 7] * 10; b = [1, 2, 5, 7];
        // i1 = [2, 3, 0, 1]; counts = [20, 10, 20, 20]; i2 = [2,3,0,1,0,2,3] * 10
        let base = [5_i32, 7, 1, 2, 1, 5, 7];
        let mut a = Vec::new();
        for _ in 0..10 {
            a.extend_from_slice(&base);
        }
        let a = rt::asarray((a, &device));
        let res = rt::unique_all(&a);
        assert_eq!(res.values.to_vec(), vec![1, 2, 5, 7]);
        assert_eq!(res.indices.to_vec(), vec![2_usize, 3, 0, 1]);
        assert_eq!(res.counts.to_vec(), vec![20_usize, 10, 20, 20]);
        let inv_base = [2_usize, 3, 0, 1, 0, 2, 3];
        let mut inv_expected = Vec::new();
        for _ in 0..10 {
            inv_expected.extend_from_slice(&inv_base);
        }
        assert_eq!(res.inverse_indices.reshape([-1]).to_vec(), inv_expected);
    }

    #[test]
    fn test_unique_zero_sized() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestUnique::test_unique_zero_sized (L822)
        crate::specify_test!("test_unique_zero_sized");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<i32, _> = rt::zeros(([0], &device));
        let res = rt::unique_all(&a);
        assert_eq!(res.values.shape(), &[0]);
        assert_eq!(res.indices.shape(), &[0]);
        assert_eq!(res.counts.shape(), &[0]);
        assert_eq!(res.inverse_indices.shape(), &[0]);
    }

    #[test]
    fn test_unique_nanequals() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestUnique::test_unique_nanequals (L1200)
        // np.unique([1,1,nan,nan,nan], equal_nan=False) == [1, nan, nan, nan];
        // rstsr mirrors the array-api aliases (distinct NaNs).
        crate::specify_test!("test_unique_nanequals");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1.0_f64, 1.0, f64::NAN, f64::NAN, f64::NAN], &device);
        let res = rt::unique_all(&a);
        let v = res.values.to_vec();
        assert_eq!(v.len(), 4);
        assert_eq!(v[0], 1.0);
        assert!(v[1..].iter().all(|x| x.is_nan()));
        assert_eq!(res.counts.to_vec(), vec![2_usize, 1, 1, 1]);
    }

    #[test]
    fn test_unique_array_api_functions() {
        // numpy: v2.5.2 |
        // lib/tests/test_arraysetops.py::TestUnique::test_unique_array_api_functions (L1208)
        // The NumPy test compares the array-api aliases against
        // np.unique(..., equal_nan=False); the alias order is not guaranteed
        // (the test sorts before comparing), so rstsr's ascending order with a
        // distinct-NaN tail is checked here.
        crate::specify_test!("test_unique_array_api_functions");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let arr =
            vec![f64::NAN, 1.0, 0.0, 4.0, -f64::NAN, -0.0, 1.0, 3.0, 4.0, f64::NAN, 5.0, -0.0, 1.0, -f64::NAN, 0.0];
        let a = rt::asarray((arr, &device));

        let res = rt::unique_all(&a);
        assert_eq!(res.values.to_vec().len(), 9);
        assert_eq!(res.counts.to_vec(), vec![4_usize, 3, 1, 2, 1, 1, 1, 1, 1]);
        let v = res.values.to_vec();
        assert!(v[5..].iter().all(|x| x.is_nan()));
        let mut finite = v[..5].to_vec();
        finite.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_eq!(finite, vec![0.0, 1.0, 3.0, 4.0, 5.0]);

        // unique_counts agrees with unique_all's counts
        assert_eq!(rt::unique_counts(&a).counts.to_vec(), res.counts.to_vec());
    }

    #[test]
    fn test_unique_inverse_shape() {
        // numpy: v2.5.2 | lib/tests/test_arraysetops.py::TestUnique::test_unique_inverse_shape
        // (L1251) https://github.com/numpy/numpy/issues/25552
        crate::specify_test!("test_unique_inverse_shape");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let arr = rt::tensor_from_nested!([[1, 2, 3], [2, 3, 1]], &device);
        for res in [rt::unique_inverse(&arr), {
            let a = rt::unique_all(&arr);
            UniqueInverse { values: a.values, inverse_indices: a.inverse_indices }
        }] {
            assert_eq!(res.values.to_vec(), vec![1, 2, 3]);
            assert_eq!(res.inverse_indices.shape(), &[2, 3]);
            // arr == values[inverse_indices]
            let vals = res.values.to_vec();
            let gathered: Vec<i32> = res.inverse_indices.reshape([-1]).to_vec().iter().map(|&i| vals[i]).collect();
            assert_eq!(gathered, arr.reshape([-1]).to_vec());
        }
    }

    #[test]
    fn test_unique_complex_signed_zeros() {
        // numpy: v2.5.2 |
        // lib/tests/test_arraysetops.py::TestUnique::test_unique_complex_signed_zeros (L1301)
        // z = [0.-1j, -0.-1j, 0]; the two signed-zero-imag entries compare
        // equal, so the unique length is len(values) - 1.
        crate::specify_test!("test_unique_complex_signed_zeros");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let z =
            rt::asarray((vec![Complex::new(0.0_f64, -1.0), Complex::new(-0.0, -1.0), Complex::new(0.0, 0.0)], &device));
        assert_eq!(rt::unique_values(&z).to_vec().len(), 2);
    }
}

#[cfg(test)]
mod custom_unique {
    use super::*;
    use num::Complex;
    static FUNC: &str = "custom_unique";

    #[test]
    fn test_unique_values_basic() {
        // orderable integers return ascending values with stable first-seen ties
        crate::specify_test!("test_unique_values_basic");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // int dtype: sorted ascending (fast path)
        let a = rt::tensor_from_nested!([3, 1, 3, 2, 1], &device);
        let expected = rt::tensor_from_nested!([1, 2, 3], &device);
        assert_equal(rt::unique_values(&a), &expected, None);
    }

    #[test]
    fn test_unique_values_2d_flatten_c_order() {
        // the transpose changes the visit sequence, but orderable values are
        // ascending and independent of the layout
        crate::specify_test!("test_unique_values_2d_flatten_c_order");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let at = a.t(); // flat C-order: 0 3 1 4 2 5
        let out = rt::unique_values(&at);
        // all distinct; sorted ascending for this dtype
        assert_eq!(out.to_vec(), vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_unique_all_fields() {
        // indices: first occurrence in the RowMajor visit sequence; inverse: input shape;
        // counts: multiplicities aligned with values
        crate::specify_test!("test_unique_all_fields");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[3, 1, 3], [1, 3, 1]], &device);
        let res = rt::unique_all(&a);
        // sorted ascending: values [1, 3]
        assert_eq!(res.values.to_vec(), vec![1, 3]);
        // first occurrence of 1 is flat 1, of 3 is flat 0
        assert_eq!(res.indices.to_vec(), vec![1, 0]);
        assert_eq!(res.inverse_indices.shape(), a.shape());
        // 3->slot 1, 1->slot 0
        assert_eq!(res.inverse_indices.reshape([-1]).to_vec(), vec![1, 0, 1, 0, 1, 0]);
        assert_eq!(res.counts.to_vec(), vec![3, 3]);
    }

    #[test]
    fn test_unique_nan_distinct() {
        // each NaN is its own unique entry (count 1 each)
        crate::specify_test!("test_unique_nan_distinct");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([f64::NAN, 1.0, f64::NAN], &device);
        let res = rt::unique_all(&a);
        let v = res.values.to_vec();
        assert_eq!(v.len(), 3);
        // NaN tail: 1.0 first, then the two distinct NaNs
        assert_eq!(v[0], 1.0);
        assert!(v[1].is_nan());
        assert!(v[2].is_nan());
        assert_eq!(res.counts.to_vec(), vec![1, 1, 1]);
        assert_eq!(res.indices.to_vec(), vec![1, 0, 2]);
    }

    #[test]
    fn test_unique_signed_zero_merge() {
        // -0.0 == 0.0: merged, first-seen encoding kept
        crate::specify_test!("test_unique_signed_zero_merge");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([-0.0_f64, 1.0, 0.0], &device);
        let res = rt::unique_all(&a);
        assert_eq!(res.values.to_vec().len(), 2);
        // first-seen encoding is -0.0 (the first input element) — assert the sign
        assert_eq!(res.values.to_vec()[0], 0.0);
        assert!(res.values.to_vec()[0].is_sign_negative());
        assert_eq!(res.values.to_vec()[1], 1.0);
        assert_eq!(res.counts.to_vec(), vec![2, 1]);
    }

    #[test]
    fn test_unique_counts_and_inverse() {
        crate::specify_test!("test_unique_counts_and_inverse");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([3, 1, 3, 2, 1], &device);
        let counts = rt::unique_counts(&a);
        assert_eq!(counts.values.to_vec(), vec![1, 2, 3]);
        assert_eq!(counts.counts.to_vec(), vec![2, 1, 2]);
        let (values, counts_tuple): (Tensor<i32, _, _>, Tensor<usize, _, _>) = rt::unique_counts(&a).into();
        assert_eq!(values.to_vec(), vec![1, 2, 3]);
        assert_eq!(counts_tuple.to_vec(), vec![2, 1, 2]);

        let inv = rt::unique_inverse(&a);
        assert_eq!(inv.values.to_vec(), vec![1, 2, 3]);
        // 3->slot 2, 1->slot 0, 3->2, 2->1, 1->0
        assert_eq!(inv.inverse_indices.to_vec(), vec![2, 0, 2, 1, 0]);
        let (values2, inverse): (Tensor<i32, _, _>, Tensor<usize, _, _>) = rt::unique_inverse(&a).into();
        assert_eq!(values2.to_vec(), vec![1, 2, 3]);
        assert_eq!(inverse.to_vec(), vec![2, 0, 2, 1, 0]);
    }

    #[test]
    fn test_unique_complex_first_occurrence() {
        // complex entries compare with == (PartialEq); the naive path keeps
        // first-occurrence order, so [1+2j, 1+2j, 0j] -> [1+2j, 0j]
        crate::specify_test!("test_unique_complex_first_occurrence");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a =
            rt::asarray((vec![Complex::new(1.0_f64, 2.0), Complex::new(1.0, 2.0), Complex::new(0.0, 0.0)], &device));
        let out = rt::unique_values(&a);
        assert_eq!(out.to_vec(), vec![Complex::new(1.0, 2.0), Complex::new(0.0, 0.0)]);
    }

    #[test]
    fn test_unique_empty() {
        crate::specify_test!("test_unique_empty");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<i32, _> = rt::zeros(([0], &device));
        let out = rt::unique_values(&a);
        assert_eq!(out.shape(), &[0]);
    }

    #[test]
    fn test_unique_values_dtype_sweep() {
        // shared 15-type sweep: orderable dtypes ascending with stable ties;
        // complex first occurrence (not sorted). half/bf16 are device-only and
        // i128/u128 stay in the CPU-only custom cell.
        crate::specify_test!("test_unique_values_dtype_sweep");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        macro_rules! check_ordered {
            ($ty:ty, $vals:expr) => {{
                let vals: Vec<$ty> = $vals;
                let mut want_values = vals.clone();
                want_values.sort();
                want_values.dedup();
                let (want_indices, want_inverse, want_counts) = expected_slot_mapping(&vals, &want_values);
                let a = rt::asarray((vals, &device));
                let r = rt::unique_all(&a);
                assert_eq!(r.values.to_vec(), want_values);
                assert_eq!(r.indices.to_vec(), want_indices);
                assert_eq!(r.counts.to_vec(), want_counts);
                assert_eq!(r.inverse_indices.to_vec(), want_inverse);
                assert_eq!(rt::unique_values(&a).to_vec(), want_values);
                assert_eq!(rt::unique_counts(&a).counts.to_vec(), want_counts);
                assert_eq!(rt::unique_inverse(&a).inverse_indices.to_vec(), want_inverse);
            }};
        }

        check_ordered!(bool, vec![true, false, true, false, true]);
        check_ordered!(i8, vec![i8::MAX, i8::MIN, 0, 1, -1, i8::MIN, i8::MAX]);
        check_ordered!(i16, vec![i16::MAX, i16::MIN, 0, -1, 1, i16::MIN, i16::MAX]);
        check_ordered!(i32, vec![i32::MAX, i32::MIN, 0, 1, -1, i32::MIN, i32::MAX]);
        check_ordered!(i64, vec![i64::MAX, i64::MIN, 0, 1, -1, i64::MIN, i64::MAX]);
        check_ordered!(isize, vec![isize::MAX, isize::MIN, 0, 1, -1, isize::MIN, isize::MAX]);
        check_ordered!(u8, vec![u8::MAX, 0, 1, 127, u8::MAX, 0]);
        check_ordered!(u16, vec![u16::MAX, 0, 1, 32768, u16::MAX]);
        check_ordered!(u32, vec![u32::MAX, 0, 1, 1 << 31, u32::MAX]);
        check_ordered!(u64, vec![u64::MAX, 0, 1, 1 << 63, u64::MAX]);
        check_ordered!(usize, vec![usize::MAX, 0, 1, usize::MAX / 2, usize::MAX]);

        macro_rules! check_float {
            ($ty:ty, $vals:expr, $want:expr) => {{
                let vals: Vec<$ty> = $vals;
                let want_values: Vec<$ty> = $want;
                let (want_indices, want_inverse, want_counts) = expected_slot_mapping(&vals, &want_values);
                let a = rt::asarray((vals, &device));
                let r = rt::unique_all(&a);
                assert_eq!(r.values.to_vec(), want_values);
                assert_eq!(r.indices.to_vec(), want_indices);
                assert_eq!(r.counts.to_vec(), want_counts);
                assert_eq!(r.inverse_indices.to_vec(), want_inverse);
                assert_eq!(rt::unique_values(&a).to_vec(), want_values);
            }};
        }
        let sub32 = f32::from_bits(1);
        check_float!(f32, vec![f32::MAX, 0.0, -1.5, f32::MIN, 2.5, f32::MIN_POSITIVE, sub32, -1.5, f32::MAX], vec![
            f32::MIN,
            -1.5,
            0.0,
            sub32,
            f32::MIN_POSITIVE,
            2.5,
            f32::MAX
        ]);
        let sub64 = f64::from_bits(1);
        check_float!(f64, vec![f64::MAX, 0.0, -1.5, f64::MIN, 2.5, f64::MIN_POSITIVE, sub64, -1.5, f64::MAX], vec![
            f64::MIN,
            -1.5,
            0.0,
            sub64,
            f64::MIN_POSITIVE,
            2.5,
            f64::MAX
        ]);

        macro_rules! check_complex {
            ($ty:ty, $vals:expr, $not_sorted:expr) => {{
                let vals: Vec<$ty> = $vals;
                let (want_values, want_indices, want_inverse, want_counts) = expected_first_occurrence_clone(&vals);
                assert_ne!(want_values, $not_sorted, "complex fixture must not be sorted");
                let a = rt::asarray((vals, &device));
                let r = rt::unique_all(&a);
                assert_eq!(r.values.to_vec(), want_values);
                assert_eq!(r.indices.to_vec(), want_indices);
                assert_eq!(r.counts.to_vec(), want_counts);
                assert_eq!(r.inverse_indices.to_vec(), want_inverse);
                assert_eq!(rt::unique_values(&a).to_vec(), want_values);
            }};
        }
        check_complex!(
            Complex<f32>,
            vec![
                Complex::new(1.0_f32, 2.0),
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 2.0),
                Complex::new(3.0, -1.0),
                Complex::new(0.0, 0.0),
                Complex::new(2.0, 0.0),
            ],
            vec![Complex::new(0.0_f32, 0.0), Complex::new(1.0, 2.0), Complex::new(2.0, 0.0), Complex::new(3.0, -1.0),]
        );
        check_complex!(
            Complex<f64>,
            vec![
                Complex::new(1.0_f64, 2.0),
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 2.0),
                Complex::new(3.0, -1.0),
                Complex::new(0.0, 0.0),
                Complex::new(2.0, 0.0),
            ],
            vec![Complex::new(0.0_f64, 0.0), Complex::new(1.0, 2.0), Complex::new(2.0, 0.0), Complex::new(3.0, -1.0),]
        );
    }

    #[test]
    fn test_unique_real_specials_bits() {
        // f32/f64 NaN payloads, signed zeros, infinities, subnormals and
        // integer/bool extremes with raw-bit and first-occurrence assertions.
        crate::specify_test!("test_unique_real_specials_bits");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);

            let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
            let nan2 = f64::from_bits(0x7ff8_0000_0000_0002);
            let neg_nan = f64::from_bits(0xfff8_0000_0000_0003);
            let snan = f64::from_bits(0x7ff0_0000_0000_0004);
            let sub = f64::from_bits(1);
            let vals64 = vec![
                nan1,
                1.0,
                nan2,
                neg_nan,
                -0.0,
                0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.0,
                snan,
                nan1,
                0.0,
                f64::MIN,
                f64::MAX,
                f64::MIN_POSITIVE,
                sub,
                -1.5,
            ];
            let want64_bits = vec![
                f64::NEG_INFINITY.to_bits(),
                f64::MIN.to_bits(),
                (-1.5_f64).to_bits(),
                (-0.0_f64).to_bits(),
                sub.to_bits(),
                f64::MIN_POSITIVE.to_bits(),
                1.0_f64.to_bits(),
                f64::MAX.to_bits(),
                f64::INFINITY.to_bits(),
                nan1.to_bits(),
                nan2.to_bits(),
                neg_nan.to_bits(),
                snan.to_bits(),
                nan1.to_bits(),
            ];
            let want64_idx = vec![7usize, 12, 16, 4, 15, 14, 1, 13, 6, 0, 2, 3, 9, 10];
            let want64_count = vec![1usize, 1, 1, 3, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1];
            let want64_inv = vec![9usize, 6, 10, 11, 3, 3, 8, 0, 6, 12, 13, 3, 1, 7, 5, 4, 2];

            let a64 = rt::asarray((vals64, &device));
            let r64 = rt::unique_all(&a64);
            assert_eq!(r64.values.to_vec().len(), want64_bits.len());
            for (i, &bits) in want64_bits.iter().enumerate() {
                assert_eq!(r64.values.to_vec()[i].to_bits(), bits, "f64 value[{i}] bits");
            }
            assert!(r64.values.to_vec()[9..].iter().all(|x| x.is_nan()), "f64 NaN tail");
            assert_eq!(r64.indices.to_vec(), want64_idx);
            assert_eq!(r64.counts.to_vec(), want64_count);
            assert_eq!(r64.inverse_indices.to_vec(), want64_inv);
            assert_eq!(rt::unique_values(&a64).to_vec().len(), want64_bits.len());
            for (i, &bits) in want64_bits.iter().enumerate() {
                assert_eq!(rt::unique_values(&a64).to_vec()[i].to_bits(), bits);
            }

            let nan1 = f32::from_bits(0x7fc0_0001);
            let nan2 = f32::from_bits(0x7fc0_0002);
            let neg_nan = f32::from_bits(0xffc0_0003);
            let snan = f32::from_bits(0x7fa0_0004);
            let sub = f32::from_bits(1);
            let vals32 = vec![
                nan1,
                1.0,
                nan2,
                neg_nan,
                -0.0,
                0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0,
                snan,
                nan1,
                0.0,
                f32::MIN,
                f32::MAX,
                f32::MIN_POSITIVE,
                sub,
                -1.5,
            ];
            let want32_bits = vec![
                f32::NEG_INFINITY.to_bits(),
                f32::MIN.to_bits(),
                (-1.5_f32).to_bits(),
                (-0.0_f32).to_bits(),
                sub.to_bits(),
                f32::MIN_POSITIVE.to_bits(),
                1.0_f32.to_bits(),
                f32::MAX.to_bits(),
                f32::INFINITY.to_bits(),
                nan1.to_bits(),
                nan2.to_bits(),
                neg_nan.to_bits(),
                snan.to_bits(),
                nan1.to_bits(),
            ];
            let a32 = rt::asarray((vals32, &device));
            let r32 = rt::unique_all(&a32);
            for (i, &bits) in want32_bits.iter().enumerate() {
                assert_eq!(r32.values.to_vec()[i].to_bits(), bits, "f32 value[{i}] bits");
            }
            assert!(r32.values.to_vec()[9..].iter().all(|x| x.is_nan()), "f32 NaN tail");
            assert_eq!(r32.indices.to_vec(), want64_idx);
            assert_eq!(r32.counts.to_vec(), want64_count);
            assert_eq!(r32.inverse_indices.to_vec(), want64_inv);
            for (i, &bits) in want32_bits.iter().enumerate() {
                assert_eq!(rt::unique_values(&a32).to_vec()[i].to_bits(), bits);
            }
        }

        // Integer extremes and bool: orderable values and first-occurrence fields.
        let i_vals = vec![i32::MAX, i32::MIN, 0, 1, i32::MAX, i32::MIN, -1, 0];
        let i_want = vec![i32::MIN, -1, 0, 1, i32::MAX];
        let (i_idx, i_inv, i_cnt) = expected_slot_mapping(&i_vals, &i_want);
        let ai = rt::asarray((i_vals, &device));
        let ri = rt::unique_all(&ai);
        assert_eq!(ri.values.to_vec(), i_want);
        assert_eq!(ri.indices.to_vec(), i_idx);
        assert_eq!(ri.counts.to_vec(), i_cnt);
        assert_eq!(ri.inverse_indices.to_vec(), i_inv);

        let u_vals = vec![u64::MAX, 0, 1, u64::MAX, 0, 1 << 63];
        let u_want = vec![0, 1, 1 << 63, u64::MAX];
        let (u_idx, u_inv, u_cnt) = expected_slot_mapping(&u_vals, &u_want);
        let au = rt::asarray((u_vals, &device));
        let ru = rt::unique_all(&au);
        assert_eq!(ru.values.to_vec(), u_want);
        assert_eq!(ru.indices.to_vec(), u_idx);
        assert_eq!(ru.counts.to_vec(), u_cnt);
        assert_eq!(ru.inverse_indices.to_vec(), u_inv);

        let b_vals = vec![true, false, true, false, false];
        let b_want = vec![false, true];
        let (b_idx, b_inv, b_cnt) = expected_slot_mapping(&b_vals, &b_want);
        let ab = rt::asarray((b_vals, &device));
        let rb = rt::unique_all(&ab);
        assert_eq!(rb.values.to_vec(), b_want);
        assert_eq!(rb.indices.to_vec(), b_idx);
        assert_eq!(rb.counts.to_vec(), b_cnt);
        assert_eq!(rb.inverse_indices.to_vec(), b_inv);
    }

    #[test]
    fn test_unique_complex_first_occurrence_specials() {
        // c32/c64 first-occurrence path: finite duplicates, component signed-zero
        // merge (first-seen bits), infinities, and NaN-bearing entries that stay
        // distinct even with identical patterns.
        crate::specify_test!("test_unique_complex_first_occurrence_specials");

        macro_rules! check_cx {
            ($base:ty) => {{
                let mut device = TESTCFG.device.clone();
                device.set_default_order(RowMajor);

                let c = |re: $base, im: $base| Complex::new(re, im);
                let nan = <$base>::NAN;
                let inf = <$base>::INFINITY;
                let ninf = <$base>::NEG_INFINITY;
                let vals = vec![
                    c(1.0, 2.0),
                    c(1.0, 2.0),
                    c(0.0, 0.0),
                    c(0.0, -1.0),
                    c(-0.0, -1.0),
                    c(inf, 1.0),
                    c(ninf, 0.0),
                    c(nan, 0.0),
                    c(nan, 0.0),
                    c(0.0, nan),
                    c(0.0, nan),
                    c(nan, nan),
                    c(nan, nan),
                    c(-0.0, 2.0),
                    c(0.0, 2.0),
                    c(2.0, 0.0),
                    c(2.0, 0.0),
                ];
                let want_idx = vec![0usize, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15];
                let want_cnt = vec![2usize, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2];
                let want_inv = vec![0usize, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 12, 12];

                let a = rt::asarray((vals, &device));
                let r = rt::unique_all(&a);
                let v = r.values.to_vec();
                assert_eq!(v.len(), want_idx.len(), "unique complex value count");
                assert_eq!(v[0], c(1.0, 2.0));
                assert_eq!(v[1], c(0.0, 0.0));
                // 0-1j vs -0-1j merge and keep the first-seen real component.
                assert_eq!(v[2].re.to_bits(), (0.0 as $base).to_bits());
                assert_eq!(v[2].im, -1.0);
                assert_eq!(v[3].re, inf);
                assert_eq!(v[3].im, 1.0);
                assert_eq!(v[4].re, ninf);
                assert_eq!(v[4].im, 0.0);
                // Identical NaN-bearing patterns stay distinct entries.
                assert!(v[5].re.is_nan() && v[5].im == 0.0);
                assert!(v[6].re.is_nan() && v[6].im == 0.0);
                assert!(v[7].re == 0.0 && v[7].im.is_nan());
                assert!(v[8].re == 0.0 && v[8].im.is_nan());
                assert!(v[9].re.is_nan() && v[9].im.is_nan());
                assert!(v[10].re.is_nan() && v[10].im.is_nan());
                // -0+2j vs +0+2j merge and keep the first-seen real component.
                assert_eq!(v[11].re.to_bits(), (-0.0 as $base).to_bits());
                assert_eq!(v[11].im, 2.0);
                assert_eq!(v[12], c(2.0, 0.0));
                assert_eq!(r.indices.to_vec(), want_idx);
                assert_eq!(r.counts.to_vec(), want_cnt);
                assert_eq!(r.inverse_indices.to_vec(), want_inv);
                assert_eq!(r.counts.to_vec().iter().sum::<usize>(), 17);

                let uv = rt::unique_values(&a).to_vec();
                assert_eq!(uv.len(), v.len());
                for (got, want) in uv.iter().zip(v.iter()) {
                    assert_eq!(got.re.to_bits(), want.re.to_bits());
                    assert_eq!(got.im.to_bits(), want.im.to_bits());
                }
                assert_eq!(rt::unique_counts(&a).counts.to_vec(), want_cnt);
            }};
        }
        check_cx!(f64);
        check_cx!(f32);
    }

    #[test]
    fn test_unique_zero_dimensional() {
        // 0-D scalars: i32, f64 (+0/-0/NaN), and Complex<f64>, under both orders.
        crate::specify_test!("test_unique_zero_dimensional");

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);

            let a: Tensor<i32, _, IxD> = rt::full(([], 7_i32, &device));
            let r = rt::unique_all(&a);
            assert_eq!(r.values.shape(), &[1]);
            assert_eq!(r.values.to_vec(), vec![7]);
            assert_eq!(r.indices.to_vec(), vec![0]);
            assert_eq!(r.counts.to_vec(), vec![1]);
            assert!(r.values.layout().offset() == 0 && r.indices.layout().offset() == 0);
            assert!(r.counts.layout().offset() == 0 && r.inverse_indices.layout().offset() == 0);
            assert_eq!(r.inverse_indices.shape().as_slice(), &[] as &[usize]);
            assert_eq!(r.inverse_indices.size(), 1);
            assert_eq!(r.inverse_indices.to_scalar(), 0);
            let uv = rt::unique_values(&a);
            assert_eq!(uv.shape(), &[1]);
            assert_eq!(uv.to_vec(), vec![7]);
            assert_eq!(rt::unique_counts(&a).counts.to_vec(), vec![1]);
            assert_eq!(rt::unique_inverse(&a).inverse_indices.to_scalar(), 0);

            for value in [0.0_f64, -0.0_f64, f64::NAN] {
                let a: Tensor<f64, _, IxD> = rt::full(([], value, &device));
                let uv = rt::unique_values(&a);
                assert_eq!(uv.shape(), &[1]);
                assert_eq!(uv.to_vec()[0].to_bits(), value.to_bits());
                let r = rt::unique_all(&a);
                assert_eq!(r.values.shape(), &[1]);
                assert_eq!(r.values.to_vec()[0].to_bits(), value.to_bits());
                assert_eq!(r.indices.to_vec(), vec![0]);
                assert_eq!(r.counts.to_vec(), vec![1]);
                assert_eq!(r.inverse_indices.shape().as_slice(), &[] as &[usize]);
                assert_eq!(r.inverse_indices.to_scalar(), 0);
            }

            let z = Complex::new(1.5_f64, -0.0);
            let a: Tensor<Complex<f64>, _, IxD> = rt::full(([], z, &device));
            let r = rt::unique_all(&a);
            assert_eq!(r.values.shape(), &[1]);
            let v = r.values.to_vec();
            assert_eq!(v[0].re.to_bits(), 1.5_f64.to_bits());
            assert_eq!(v[0].im.to_bits(), (-0.0_f64).to_bits());
            assert_eq!(r.indices.to_vec(), vec![0]);
            assert_eq!(r.counts.to_vec(), vec![1]);
            assert_eq!(r.inverse_indices.shape().as_slice(), &[] as &[usize]);
            assert_eq!(r.inverse_indices.to_scalar(), 0);
            let uv = rt::unique_values(&a).to_vec();
            assert_eq!(uv.len(), 1);
            assert_eq!(uv[0].re.to_bits(), 1.5_f64.to_bits());
            assert_eq!(uv[0].im.to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn test_unique_empty_shapes_and_inverse() {
        // Empty shapes preserve shapes/layouts and skip all data work; an empty
        // sliced view with a nonzero offset is also accepted.
        crate::specify_test!("test_unique_empty_shapes_and_inverse");

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);

            let empty_values_layout = vec![0usize].new_contig(None, order);
            for shape in [vec![0usize], vec![0, 3], vec![3, 0], vec![0, 0], vec![2, 0, 3]] {
                let a: Tensor<i32, _, IxD> = rt::zeros((shape.clone(), &device));
                let r = rt::unique_all(&a);
                assert_eq!(r.values.shape(), &[0], "{shape:?}: values shape");
                assert_eq!(r.indices.shape(), &[0], "{shape:?}: indices shape");
                assert_eq!(r.counts.shape(), &[0], "{shape:?}: counts shape");
                assert_eq!(r.inverse_indices.shape().as_slice(), shape.as_slice(), "{shape:?}: inverse shape");
                assert_eq!(r.values.layout().offset(), 0);
                assert_eq!(r.values.stride().as_slice(), empty_values_layout.stride().as_slice());
                assert_eq!(r.indices.layout().offset(), 0);
                assert_eq!(r.indices.stride().as_slice(), empty_values_layout.stride().as_slice());
                assert_eq!(r.counts.layout().offset(), 0);
                assert_eq!(r.counts.stride().as_slice(), empty_values_layout.stride().as_slice());
                let want_inv_layout = shape.new_contig(None, order);
                assert_eq!(r.inverse_indices.layout().offset(), 0);
                assert_eq!(
                    r.inverse_indices.stride().as_slice(),
                    want_inv_layout.stride().as_slice(),
                    "{shape:?}: inverse stride"
                );

                assert_eq!(rt::unique_values(&a).shape(), &[0]);
                assert_eq!(rt::unique_counts(&a).values.shape(), &[0]);
                assert_eq!(rt::unique_counts(&a).counts.shape(), &[0]);
                assert_eq!(rt::unique_inverse(&a).values.shape(), &[0]);
                assert_eq!(rt::unique_inverse(&a).inverse_indices.shape().as_slice(), shape.as_slice());
            }

            // Empty sliced view with a nonzero storage offset.
            let base = rt::arange((12, &device)).into_shape([3, 4]);
            let empty = base.i((slice!(1, 2), slice!(2, 2)));
            assert_eq!(empty.shape(), &[1, 0]);
            assert!(empty.layout().offset() > 0, "empty view offset");
            let r = rt::unique_all(&empty);
            assert_eq!(r.values.shape(), &[0]);
            assert_eq!(r.indices.shape(), &[0]);
            assert_eq!(r.counts.shape(), &[0]);
            assert_eq!(r.inverse_indices.shape(), &[1, 0]);
            assert_eq!(r.inverse_indices.layout().offset(), 0);
            assert_eq!(r.values.layout().offset(), 0);
            assert_eq!(rt::unique_values(&empty).shape(), &[0]);

            // Nonempty outputs are fresh, default-order and non-aliasing.
            let a = rt::tensor_from_nested!([2_i32, 1, 2], &device);
            let uv = rt::unique_values(&a);
            assert_eq!(uv.to_vec(), vec![1, 2]);
            assert!(!core::ptr::addr_eq(uv.as_ptr(), a.as_ptr()));
            assert_eq!(uv.layout().offset(), 0);
            let r = rt::unique_all(&a);
            assert!(!core::ptr::addr_eq(r.values.as_ptr(), a.as_ptr()));
            assert!(!core::ptr::addr_eq(r.indices.as_ptr(), a.as_ptr()));
            assert!(!core::ptr::addr_eq(r.inverse_indices.as_ptr(), a.as_ptr()));
            assert!(!core::ptr::addr_eq(r.counts.as_ptr(), a.as_ptr()));
            assert!(!core::ptr::addr_eq(r.values.as_ptr(), r.indices.as_ptr()));
            assert!(!core::ptr::addr_eq(r.values.as_ptr(), r.inverse_indices.as_ptr()));
            assert!(!core::ptr::addr_eq(r.inverse_indices.as_ptr(), r.counts.as_ptr()));
        }
    }

    #[test]
    fn test_unique_layouts_and_broadcast() {
        // Transposed, negative-stride, offset/stepped views and stride-0
        // broadcasts, for integer (sorted) and complex (first-occurrence)
        // fixtures; expected values come from the naive oracle over each
        // tensor's default-order visit sequence.
        crate::specify_test!("test_unique_layouts_and_broadcast");

        let c = |re: f64, im: f64| Complex::new(re, im);
        macro_rules! check_int {
            ($a:expr, $order:expr, $label:literal) => {{
                let a = $a;
                let n = a.size();
                let visit: Vec<i32> = a.to_contig($order).into_shape([n]).to_vec();
                let (want_v, want_i, want_inv, want_c) = expected_orderable_i32(&visit);
                let r = rt::unique_all(&a);
                assert_eq!(r.values.to_vec(), want_v, "{} values", $label);
                assert_eq!(r.indices.to_vec(), want_i, "{} indices", $label);
                assert_eq!(r.counts.to_vec(), want_c, "{} counts", $label);
                assert_eq!(r.inverse_indices.shape(), a.shape(), "{} inverse shape", $label);
                assert_eq!(
                    r.inverse_indices.to_contig($order).into_shape([n]).to_vec(),
                    want_inv,
                    "{} inverse",
                    $label
                );
                assert_eq!(rt::unique_values(&a).to_vec(), want_v, "{} values-only", $label);
                assert_eq!(r.values.layout().offset(), 0, "{} values offset", $label);
                assert_eq!(r.inverse_indices.layout().offset(), 0, "{} inverse offset", $label);
            }};
        }
        macro_rules! check_cx {
            ($a:expr, $order:expr, $label:literal) => {{
                let a = $a;
                let n = a.size();
                let visit: Vec<Complex<f64>> = a.to_contig($order).into_shape([n]).to_vec();
                let (want_v, want_i, want_inv, want_c) = expected_first_occurrence_clone(&visit);
                let r = rt::unique_all(&a);
                assert_eq!(r.values.to_vec(), want_v, "{} values", $label);
                assert_eq!(r.indices.to_vec(), want_i, "{} indices", $label);
                assert_eq!(r.counts.to_vec(), want_c, "{} counts", $label);
                assert_eq!(r.inverse_indices.shape(), a.shape(), "{} inverse shape", $label);
                assert_eq!(
                    r.inverse_indices.to_contig($order).into_shape([n]).to_vec(),
                    want_inv,
                    "{} inverse",
                    $label
                );
                assert_eq!(rt::unique_values(&a).to_vec(), want_v, "{} values-only", $label);
                assert_eq!(r.values.layout().offset(), 0, "{} values offset", $label);
                assert_eq!(r.inverse_indices.layout().offset(), 0, "{} inverse offset", $label);
            }};
        }

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);

            // Integer [3, 4] base; views exercise order-dependent visit sequences.
            let logical = vec![5_i32, 2, 5, 1, 2, 1, 5, 2, 5, 5, 1, 2];
            let mem = logical_to_memory(&logical, &[3, 4], order);
            let base = rt::asarray((mem, [3usize, 4], &device));
            check_int!(base.t(), order, "int transpose");
            check_int!(base.i((slice!(None, None, -1), slice!(None, None, -1))), order, "int negative flip");
            check_int!(base.i((slice!(1, None), slice!(1, 3))), order, "int sliced offset");
            check_int!(base.i((slice!(0, None, 2), slice!(0, None, 2))), order, "int stepped");

            // Integer broadcasts [1, 3] -> [2, 3] and [3, 1] -> [3, 4].
            let row = rt::asarray((vec![4_i32, 2, 4], &device)).into_shape([1, 3]);
            check_int!(rt::broadcast_to(&row, vec![2, 3]), order, "int broadcast 1x3");
            let col = rt::asarray((vec![3_i32, 1, 3], &device)).into_shape([3, 1]);
            check_int!(rt::broadcast_to(&col, vec![3, 4]), order, "int broadcast 3x1");

            // Complex [2, 3] base; finite duplicates keep first-occurrence order.
            let clogical = vec![c(1.0, 2.0), c(0.0, 0.0), c(1.0, 2.0), c(-1.0, 0.0), c(2.0, -1.0), c(0.0, 0.0)];
            let cmem = logical_to_memory(&clogical, &[2, 3], order);
            let cbase = rt::asarray((cmem, [2usize, 3], &device));
            check_cx!(cbase.t(), order, "complex transpose");
            check_cx!(cbase.flip(1), order, "complex negative flip");
            check_cx!(cbase.i((slice!(1, None), slice!(0, None, 2))), order, "complex sliced offset");
            check_cx!(cbase.i((slice!(0, None, 2), slice!(0, None, 2))), order, "complex stepped");

            // Complex broadcasts [1, 3] -> [2, 3] and [3, 1] -> [3, 4].
            let crow = rt::asarray((vec![c(1.0, 2.0), c(0.0, 0.0), c(1.0, 2.0)], &device)).into_shape([1, 3]);
            check_cx!(rt::broadcast_to(&crow, vec![2, 3]), order, "complex broadcast 1x3");
            let ccol = rt::asarray((vec![c(2.0, 1.0), c(1.0, 2.0), c(2.0, 1.0)], &device)).into_shape([3, 1]);
            check_cx!(rt::broadcast_to(&ccol, vec![3, 4]), order, "complex broadcast 3x1");
        }
    }

    #[test]
    fn test_unique_inverse_roundtrip_invariants() {
        // Conservation/roundtrip invariants across all-equal, all-unique,
        // reverse-sorted, dedup-heavy, NaN/±0 and complex fixtures, in both
        // default orders: counts sum, inverse coverage, first-occurrence
        // indices, gather reconstruction, and wrapper/associated consistency.
        crate::specify_test!("test_unique_inverse_roundtrip_invariants");

        macro_rules! check_basic {
            ($order:expr, $a:expr, $visit:expr, $same:expr, $ctx:expr) => {{
                let order = $order;
                let a = $a;
                let visit = &$visit;
                let same = $same;
                let n = visit.len();
                let r = rt::unique_all(a);
                let v = r.values.to_vec();
                let u = v.len();
                let idx = r.indices.to_vec();
                let cnt = r.counts.to_vec();
                let inv = r.inverse_indices.to_contig(order).into_shape([n]).to_vec();
                assert_eq!(a.size(), n, "{}: input size", $ctx);
                assert_eq!(r.values.shape(), &[u], "{}: values shape", $ctx);
                assert_eq!(r.indices.shape(), &[u], "{}: indices shape", $ctx);
                assert_eq!(r.counts.shape(), &[u], "{}: counts shape", $ctx);
                assert_eq!(r.inverse_indices.shape(), a.shape(), "{}: inverse shape", $ctx);
                assert_eq!(idx.len(), u, "{}: indices length", $ctx);
                assert_eq!(cnt.len(), u, "{}: counts length", $ctx);
                assert_eq!(inv.len(), n, "{}: inverse length", $ctx);
                assert_eq!(cnt.iter().sum::<usize>(), n, "{}: counts sum", $ctx);
                assert!(inv.iter().all(|&s| s < u), "{}: inverse slot range", $ctx);
                for j in 0..u {
                    let first = (0..n).find(|&t| inv[t] == j).unwrap_or_else(|| panic!("{}: slot {j} unused", $ctx));
                    assert_eq!(idx[j], first, "{}: first index slot {j}", $ctx);
                    assert_eq!(cnt[j], (0..n).filter(|&t| inv[t] == j).count(), "{}: count slot {j}", $ctx);
                    assert!(same(&v[j], &visit[first]), "{}: first occurrence slot {j}", $ctx);
                }
                for t in 0..n {
                    assert!(same(&v[inv[t]], &visit[t]), "{}: inverse roundtrip visit {t}", $ctx);
                }
                let uv = rt::unique_values(a);
                assert_eq!(uv.shape(), &[u], "{}: values-only shape", $ctx);
                let uv_v = uv.to_vec();
                for j in 0..u {
                    assert!(same(&uv_v[j], &v[j]), "{}: unique_values slot {j}", $ctx);
                }
                let uc = rt::unique_counts(a);
                assert_eq!(uc.counts.to_vec(), cnt, "{}: counts wrapper", $ctx);
                let uc_v = uc.values.to_vec();
                for j in 0..u {
                    assert!(same(&uc_v[j], &v[j]), "{}: counts values slot {j}", $ctx);
                }
                let ui = rt::unique_inverse(a);
                assert_eq!(
                    ui.inverse_indices.to_contig(order).into_shape([n]).to_vec(),
                    inv,
                    "{}: inverse wrapper",
                    $ctx
                );
                let ui_v = ui.values.to_vec();
                for j in 0..u {
                    assert!(same(&ui_v[j], &v[j]), "{}: inverse values slot {j}", $ctx);
                }
                let ra = a.unique_all();
                let ra_v = ra.values.to_vec();
                for j in 0..u {
                    assert!(same(&ra_v[j], &v[j]), "{}: associated values slot {j}", $ctx);
                }
                assert_eq!(ra.indices.to_vec(), idx, "{}: associated indices", $ctx);
                assert_eq!(ra.counts.to_vec(), cnt, "{}: associated counts", $ctx);
                assert_eq!(
                    ra.inverse_indices.to_contig(order).into_shape([n]).to_vec(),
                    inv,
                    "{}: associated inverse",
                    $ctx
                );
                (v, idx, cnt, inv)
            }};
        }

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);

            // i32: all-equal, all-unique, reverse-sorted, dedup-heavy, and 2-D.
            macro_rules! check_i32_fixture {
                ($vals:expr, $ctx:expr) => {{
                    let visit: Vec<i32> = $vals;
                    let a = rt::asarray((visit.clone(), &device));
                    let _ = check_basic!(order, &a, visit, |x: &i32, y: &i32| x == y, $ctx);
                }};
            }
            check_i32_fixture!(vec![7_i32; 8], "i32 all equal");
            check_i32_fixture!(vec![0_i32, 1, 2, 3, 4, 5, 6, 7], "i32 all unique");
            check_i32_fixture!(vec![8_i32, 7, 6, 5, 4, 3, 2, 1], "i32 reverse sorted");
            check_i32_fixture!(vec![5_i32, 5, 5, 1, 5, 2, 1, 5, 2, 1, 2, 1, 4, 4, 5, 1], "i32 dedup heavy");

            let logical = vec![3_i32, 1, 3, 2, 1, 2];
            let mem = logical_to_memory(&logical, &[2, 3], order);
            let a = rt::asarray((mem, [2usize, 3], &device));
            let visit: Vec<i32> = a.to_contig(order).into_shape([6]).to_vec();
            let _ = check_basic!(order, &a, visit, |x: &i32, y: &i32| x == y, "i32 2-D grid");

            // f64 NaN payloads and ±0 first-seen merge in a 2-D grid.
            let nan1 = f64::from_bits(0x7ff8_0000_0000_0011);
            let nan2 = f64::from_bits(0x7ff8_0000_0000_0012);
            let logical = vec![nan1, -0.0, 1.0, 0.0, nan1, nan2, 1.0, -0.0];
            let mem = logical_to_memory(&logical, &[2, 4], order);
            let a = rt::asarray((mem, [2usize, 4], &device));
            let visit: Vec<f64> = a.to_contig(order).into_shape([8]).to_vec();
            let same_f64 = |x: &f64, y: &f64| {
                if x.is_nan() || y.is_nan() {
                    x.is_nan() && y.is_nan() && x.to_bits() == y.to_bits()
                } else {
                    x == y
                }
            };
            let (v, idx, cnt, inv) = check_basic!(order, &a, visit, same_f64, "f64 NaN/±0");
            for j in 0..v.len() {
                let orig = visit[idx[j]];
                assert_eq!(v[j].to_bits(), orig.to_bits(), "f64 first-seen bits slot {j}");
            }
            let mut zero_slots = 0usize;
            for j in 0..v.len() {
                if v[j] == 0.0 {
                    zero_slots += 1;
                    assert_eq!(cnt[j], 3, "f64 ±0 merge count");
                }
                if v[j].is_nan() {
                    assert_eq!(cnt[j], 1, "f64 distinct NaN count");
                }
            }
            assert_eq!(zero_slots, 1, "f64 one merged ±0 slot");
            for t in 0..visit.len() {
                let got = v[inv[t]];
                let orig = visit[t];
                if orig.is_nan() {
                    assert_eq!(got.to_bits(), orig.to_bits(), "f64 NaN bit roundtrip visit {t}");
                } else if orig == 0.0 {
                    assert_eq!(got, 0.0, "f64 ±0 roundtrip visit {t}");
                } else {
                    assert_eq!(got.to_bits(), orig.to_bits(), "f64 finite bit roundtrip visit {t}");
                }
            }

            // Complex: finite duplicates, component signed-zero merge, and
            // NaN-bearing entries distinct. Both memory layouts give the same
            // logical visit here; cross-order visits are covered by the
            // device_order cells.
            let logical = vec![
                Complex::new(1.0, 2.0),
                Complex::new(0.0, -1.0),
                Complex::new(1.0, 2.0),
                Complex::new(-0.0, -1.0),
                Complex::new(f64::NAN, 0.0),
                Complex::new(f64::NAN, 0.0),
            ];
            let mem = logical_to_memory(&logical, &[2, 3], order);
            let a = rt::asarray((mem, [2usize, 3], &device));
            let visit: Vec<Complex<f64>> = a.to_contig(order).into_shape([6]).to_vec();
            let same_cx = |x: &Complex<f64>, y: &Complex<f64>| {
                let nan_x = x.re.is_nan() || x.im.is_nan();
                let nan_y = y.re.is_nan() || y.im.is_nan();
                if nan_x || nan_y {
                    x.re.is_nan() == y.re.is_nan()
                        && x.im.is_nan() == y.im.is_nan()
                        && (x.re.is_nan() || x.re.to_bits() == y.re.to_bits())
                        && (x.im.is_nan() || x.im.to_bits() == y.im.to_bits())
                } else {
                    x == y
                }
            };
            let (v, idx, cnt, inv) = check_basic!(order, &a, visit, same_cx, "complex roundtrip");
            assert_eq!(v.len(), 4, "complex unique count");
            for j in 0..v.len() {
                let orig = visit[idx[j]];
                assert_eq!(v[j].re.to_bits(), orig.re.to_bits(), "complex first-seen re bits slot {j}");
                assert_eq!(v[j].im.to_bits(), orig.im.to_bits(), "complex first-seen im bits slot {j}");
                if v[j].re.is_nan() || v[j].im.is_nan() {
                    assert_eq!(cnt[j], 1, "complex distinct NaN-bearing count");
                }
            }
            for t in 0..visit.len() {
                let got = v[inv[t]];
                let orig = visit[t];
                if orig.re.is_nan() || orig.im.is_nan() {
                    assert_eq!(got.re.to_bits(), orig.re.to_bits(), "complex NaN re bits visit {t}");
                    assert_eq!(got.im.to_bits(), orig.im.to_bits(), "complex NaN im bits visit {t}");
                } else {
                    assert_eq!(got, orig, "complex finite roundtrip visit {t}");
                    if orig.re != 0.0 {
                        assert_eq!(got.re.to_bits(), orig.re.to_bits(), "complex finite re bits visit {t}");
                    }
                    if orig.im != 0.0 {
                        assert_eq!(got.im.to_bits(), orig.im.to_bits(), "complex finite im bits visit {t}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod device_order {
    use super::*;
    use num::Complex;
    static FUNC: &str = "device_order";

    #[test]
    fn test_unique_all_first_occurrence_col_major() {
        crate::specify_test!("test_unique_all_first_occurrence_col_major");

        // the first-occurrence visit sequence (and the flat `indices`) follow
        // the device default order
        let mut device = TESTCFG.device.clone();
        device.set_default_order(ColMajor);

        // values [7 7 8 9 8 9] filled in device order: [[7 8 8], [7 9 9]]
        let a = rt::asarray((vec![7_i32, 7, 8, 9, 8, 9], &device)).into_shape([2, 3]);
        let u = rt::unique_all(&a);
        assert_eq!(u.values.to_vec(), vec![7, 8, 9]); // ascending is value-defined
        assert_eq!(u.counts.to_vec(), vec![2, 2, 2]);
        assert_eq!(u.indices.to_vec(), vec![0, 2, 3]); // col-major first occurrence
        assert_eq!(u.inverse_indices.stride(), &[1, 2]); // device-order contig
        assert_eq!(format!("{}", u.inverse_indices), "[[ 0 1 1]\n [ 0 2 2]]");
    }

    #[test]
    fn test_unique_values_complex_col_major() {
        crate::specify_test!("test_unique_values_complex_col_major");

        // complex takes the first-occurrence path (no `ExtSortCmp` order):
        // the sequence follows the visit order, and the two orders differ
        let mut device = TESTCFG.device.clone();
        device.set_default_order(ColMajor);

        let vals = (0..6).map(|i| Complex::new(i as f64, 0.0)).collect::<Vec<_>>();
        let a = rt::asarray((vals, &device)).into_shape([2, 3]); // [[0 2 4], [1 3 5]]
        let out = rt::unique_values(&a);
        assert_eq!(out.to_vec(), (0..6).map(|i| Complex::new(i as f64, 0.0)).collect::<Vec<_>>());

        // the same logical tensor filled row-major visits [0 2 4 1 3 5] instead:
        // the first-occurrence sequence genuinely depends on the visit order
        let mut device_rm = TESTCFG.device.clone();
        device_rm.set_default_order(RowMajor);
        let vals_rm: Vec<Complex<f64>> = [0.0, 2.0, 4.0, 1.0, 3.0, 5.0].iter().map(|&i| Complex::new(i, 0.0)).collect();
        let a_rm = rt::asarray((vals_rm, &device_rm)).into_shape([2, 3]);
        assert_eq!(format!("{a}"), format!("{a_rm}"));
        let out_rm = rt::unique_values(&a_rm);
        let expected_rm: Vec<Complex<f64>> =
            [0.0, 2.0, 4.0, 1.0, 3.0, 5.0].iter().map(|&i| Complex::new(i, 0.0)).collect();
        assert_eq!(out_rm.to_vec(), expected_rm);
    }

    #[test]
    fn test_unique_cross_order_bits_and_slots() {
        // Off-diagonal NaN payloads (A/B/C), ±0 and finite duplicates in a 2x4
        // logical tensor: both orders agree on the ascending finite sequence,
        // while ±0 first-seen bits, NaN tail order, indices and inverse slots
        // follow the visit sequence.
        crate::specify_test!("test_unique_cross_order_bits_and_slots");

        let nan_a = f64::from_bits(0x7ff8_0000_0000_000a);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_000b);
        let nan_c = f64::from_bits(0xfff8_0000_0000_000c);
        let logical = vec![1.0_f64, nan_a, -0.0, 2.0, nan_b, 0.0, 1.0, nan_c];

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);
            let mem = logical_to_memory(&logical, &[2, 4], order);
            let a = rt::asarray((mem, [2usize, 4], &device));
            let r = rt::unique_all(&a);
            let v = r.values.to_vec();
            assert_eq!(v.len(), 6);
            assert_eq!(v[0], 0.0);
            assert_eq!(v[1], 1.0);
            assert_eq!(v[2], 2.0);
            assert!(v[3].is_nan() && v[4].is_nan() && v[5].is_nan());
            let inv = r.inverse_indices.to_contig(order).into_shape([8]).to_vec();
            assert_eq!(r.values.shape(), &[6]);
            assert_eq!(r.inverse_indices.shape(), &[2, 4]);
            if order == RowMajor {
                assert_eq!(v[0].to_bits(), (-0.0_f64).to_bits(), "row-major ±0 first-seen bits");
                assert_eq!(
                    [v[3].to_bits(), v[4].to_bits(), v[5].to_bits()],
                    [nan_a.to_bits(), nan_b.to_bits(), nan_c.to_bits()],
                    "row-major NaN tail order"
                );
                assert_eq!(r.indices.to_vec(), vec![2, 0, 3, 1, 4, 7]);
                assert_eq!(r.counts.to_vec(), vec![2, 2, 1, 1, 1, 1]);
                assert_eq!(inv, vec![1, 3, 0, 2, 4, 0, 1, 5]);
            } else {
                assert_eq!(v[0].to_bits(), (0.0_f64).to_bits(), "col-major ±0 first-seen bits");
                assert_eq!(
                    [v[3].to_bits(), v[4].to_bits(), v[5].to_bits()],
                    [nan_b.to_bits(), nan_a.to_bits(), nan_c.to_bits()],
                    "col-major NaN tail order"
                );
                assert_eq!(r.indices.to_vec(), vec![3, 0, 6, 1, 2, 7]);
                assert_eq!(r.counts.to_vec(), vec![2, 2, 1, 1, 1, 1]);
                assert_eq!(inv, vec![1, 3, 4, 0, 0, 1, 2, 5]);
            }
            let uv = rt::unique_values(&a).to_vec();
            assert_eq!(uv.len(), v.len());
            for (got, want) in uv.iter().zip(v.iter()) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn test_unique_complex_order_both_orders() {
        // 2-D complex [2,3]: complex first-occurrence order genuinely differs
        // between RowMajor and ColMajor; finite duplicates merge, the signed-zero
        // component keeps first-seen bits, NaN-bearing entries stay distinct, and
        // the output is not sorted.
        crate::specify_test!("test_unique_complex_order_both_orders");

        macro_rules! check_cx_order {
            ($base:ty) => {{
                let c = |re: $base, im: $base| Complex::new(re, im);
                let logical =
                    vec![c(3.0, -1.0), c(1.0, 2.0), c(3.0, -1.0), c(-0.0, 0.0), c(<$base>::NAN, 1.0), c(1.0, 2.0)];
                let sorted_finite = vec![c(-0.0, 0.0), c(1.0, 2.0), c(3.0, -1.0)];
                for order in [RowMajor, ColMajor] {
                    let mut device = TESTCFG.device.clone();
                    device.set_default_order(order);
                    let mem = logical_to_memory(&logical, &[2, 3], order);
                    let a = rt::asarray((mem, [2usize, 3], &device));
                    let r = rt::unique_all(&a);
                    let v = r.values.to_vec();
                    assert_eq!(v.len(), 4);
                    assert_eq!(r.values.shape(), &[4]);
                    assert_eq!(r.inverse_indices.shape(), &[2, 3]);
                    let inv = r.inverse_indices.to_contig(order).into_shape([6]).to_vec();
                    if order == RowMajor {
                        assert_eq!(r.indices.to_vec(), vec![0, 1, 3, 4]);
                        assert_eq!(r.counts.to_vec(), vec![2, 2, 1, 1]);
                        assert_eq!(inv, vec![0, 1, 0, 2, 3, 1]);
                        assert_eq!(v[0], c(3.0, -1.0));
                        assert_eq!(v[1], c(1.0, 2.0));
                        assert!(v[2].re.is_sign_negative() && v[2].re == 0.0 && v[2].im == 0.0);
                        assert!(v[3].re.is_nan() && v[3].im == 1.0);
                    } else {
                        assert_eq!(r.indices.to_vec(), vec![0, 1, 2, 3]);
                        assert_eq!(r.counts.to_vec(), vec![2, 1, 2, 1]);
                        assert_eq!(inv, vec![0, 1, 2, 3, 0, 2]);
                        assert_eq!(v[0], c(3.0, -1.0));
                        assert!(v[1].re.is_sign_negative() && v[1].re == 0.0 && v[1].im == 0.0);
                        assert_eq!(v[2], c(1.0, 2.0));
                        assert!(v[3].re.is_nan() && v[3].im == 1.0);
                    }
                    assert_ne!(v[..3].to_vec(), sorted_finite, "complex output must not be sorted");

                    let uv = rt::unique_values(&a).to_vec();
                    assert_eq!(uv.len(), 4);
                    assert_eq!(uv[0], c(3.0, -1.0));
                    if order == RowMajor {
                        assert_eq!(uv[1], c(1.0, 2.0));
                        assert!(uv[2].re.is_sign_negative() && uv[2].im == 0.0);
                    } else {
                        assert!(uv[1].re.is_sign_negative() && uv[1].im == 0.0);
                        assert_eq!(uv[2], c(1.0, 2.0));
                    }
                    assert!(uv[3].re.is_nan() && uv[3].im == 1.0);
                }
            }};
        }
        check_cx_order!(f64);
        check_cx_order!(f32);
    }

    #[test]
    fn test_unique_output_layouts_both_orders() {
        // Default-order output layouts, logical format/print, fresh non-aliasing
        // storage, and consistency across all four wrapper forms under both orders.
        crate::specify_test!("test_unique_output_layouts_both_orders");

        for order in [RowMajor, ColMajor] {
            let mut device = TESTCFG.device.clone();
            device.set_default_order(order);

            macro_rules! check_out {
                ($t:expr, $shape:expr) => {{
                    let t = $t;
                    let shape: Vec<usize> = $shape;
                    let want = shape.new_contig(None, order);
                    assert_eq!(t.shape().as_slice(), shape.as_slice());
                    assert_eq!(t.layout().offset(), 0);
                    assert_eq!(t.layout().stride().as_slice(), want.stride().as_slice());
                }};
            }
            macro_rules! check_fixture {
                ($logical:expr, $shape:expr, $label:literal) => {{
                    let logical: Vec<i32> = $logical;
                    let shape: Vec<usize> = $shape;
                    let n = logical.len();
                    let mem = logical_to_memory(&logical, &shape, order);
                    let a = rt::asarray((mem, shape.clone(), &device));
                    let visit: Vec<i32> = a.to_contig(order).into_shape([n]).to_vec();
                    let (want_v, want_i, want_inv, want_c) = expected_orderable_i32(&visit);
                    let u = want_v.len();
                    let r = rt::unique_all(&a);
                    check_out!(&r.values, vec![u]);
                    check_out!(&r.indices, vec![u]);
                    check_out!(&r.counts, vec![u]);
                    check_out!(&r.inverse_indices, a.shape().clone());
                    assert_eq!(r.values.to_vec(), want_v, "{}: values", $label);
                    assert_eq!(r.indices.to_vec(), want_i, "{}: indices", $label);
                    assert_eq!(r.counts.to_vec(), want_c, "{}: counts", $label);
                    assert_eq!(
                        r.inverse_indices.to_contig(order).into_shape([n]).to_vec(),
                        want_inv,
                        "{}: inverse",
                        $label
                    );

                    // Logical format/print agrees with the expected tensor built in this order.
                    let expected_values = rt::asarray((want_v.clone(), &device));
                    assert_eq!(format!("{}", r.values), format!("{}", expected_values), "{}: values format", $label);
                    let inv_mem = logical_to_memory(&want_inv, &shape, order);
                    let expected_inverse = rt::asarray((inv_mem, shape.clone(), &device));
                    assert_eq!(
                        format!("{}", r.inverse_indices),
                        format!("{}", expected_inverse),
                        "{}: inverse format",
                        $label
                    );

                    // Fresh, non-aliasing outputs.
                    assert!(!core::ptr::addr_eq(r.values.as_ptr(), a.as_ptr()));
                    assert!(!core::ptr::addr_eq(r.indices.as_ptr(), a.as_ptr()));
                    assert!(!core::ptr::addr_eq(r.inverse_indices.as_ptr(), a.as_ptr()));
                    assert!(!core::ptr::addr_eq(r.counts.as_ptr(), a.as_ptr()));
                    assert!(!core::ptr::addr_eq(r.values.as_ptr(), r.indices.as_ptr()));
                    assert!(!core::ptr::addr_eq(r.values.as_ptr(), r.inverse_indices.as_ptr()));
                    assert!(!core::ptr::addr_eq(r.indices.as_ptr(), r.counts.as_ptr()));

                    // unique_values / unique_counts / unique_inverse use the same layouts.
                    let uv = rt::unique_values(&a);
                    check_out!(&uv, vec![u]);
                    assert_eq!(uv.to_vec(), want_v, "{}: values-only", $label);
                    assert!(!core::ptr::addr_eq(uv.as_ptr(), a.as_ptr()));
                    let uc = rt::unique_counts(&a);
                    check_out!(&uc.values, vec![u]);
                    check_out!(&uc.counts, vec![u]);
                    assert_eq!(uc.values.to_vec(), want_v);
                    assert_eq!(uc.counts.to_vec(), want_c);
                    let ui = rt::unique_inverse(&a);
                    check_out!(&ui.values, vec![u]);
                    check_out!(&ui.inverse_indices, a.shape().clone());
                    assert_eq!(ui.values.to_vec(), want_v);
                    assert_eq!(ui.inverse_indices.to_contig(order).into_shape([n]).to_vec(), want_inv);
                }};
            }

            check_fixture!(vec![5_i32, 1, 5], vec![3usize, 1], "2-D 3x1");
            check_fixture!(vec![2_i32, 2], vec![1usize, 2], "2-D 1x2");
            check_fixture!(vec![4_i32, 2, 4, 1, 2, 4, 1, 4], vec![2usize, 2, 2], "3-D 2x2x2");
            check_fixture!(vec![7_i32, 7, 3], vec![3usize], "1-D");

            // Empty output layouts: values/indices/counts are [0] and inverse keeps
            // the input shape, both with default-order contiguity and offset 0.
            let empty: Tensor<i32, _, IxD> = rt::zeros(([0], &device));
            let r = rt::unique_all(&empty);
            check_out!(&r.values, vec![0usize]);
            check_out!(&r.indices, vec![0usize]);
            check_out!(&r.counts, vec![0usize]);
            check_out!(&r.inverse_indices, vec![0usize]);
            let uv = rt::unique_values(&empty);
            check_out!(&uv, vec![0usize]);
            let uc = rt::unique_counts(&empty);
            check_out!(&uc.values, vec![0usize]);
            check_out!(&uc.counts, vec![0usize]);
            let ui = rt::unique_inverse(&empty);
            check_out!(&ui.values, vec![0usize]);
            check_out!(&ui.inverse_indices, vec![0usize]);
        }
    }
}

#[cfg(test)]
mod associated_methods {
    use super::*;
    use num::Complex;
    static FUNC: &str = "associated_methods";

    #[test]
    #[allow(clippy::type_complexity)]
    fn test_unique_associated_methods_and_tuples() {
        // Functions, fallible twins, associated methods, struct fields and tuple
        // conversions agree for orderable and complex inputs.
        crate::specify_test!("test_unique_associated_methods_and_tuples");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([3_i32, 1, 3, 2, 1], &device);
        let want_v = vec![1_i32, 2, 3];
        let want_i = vec![1usize, 3, 0];
        let want_c = vec![2usize, 1, 2];
        let want_inv = vec![2usize, 0, 2, 1, 0];

        // Function and associated-method surface, including fallible twins.
        assert_eq!(rt::unique_values(&a).to_vec(), want_v);
        assert_eq!(a.unique_values().to_vec(), want_v);
        assert_eq!(rt::unique_values_f(&a).unwrap().to_vec(), want_v);
        assert_eq!(a.unique_values_f().unwrap().to_vec(), want_v);

        let uc = rt::unique_counts(&a);
        assert_eq!(uc.values.to_vec(), want_v);
        assert_eq!(uc.counts.to_vec(), want_c);
        let ucm = a.unique_counts();
        assert_eq!(ucm.values.to_vec(), want_v);
        assert_eq!(ucm.counts.to_vec(), want_c);
        let ucf = rt::unique_counts_f(&a).unwrap();
        assert_eq!(ucf.values.to_vec(), want_v);
        assert_eq!(ucf.counts.to_vec(), want_c);
        let ucfm = a.unique_counts_f().unwrap();
        assert_eq!(ucfm.values.to_vec(), want_v);
        assert_eq!(ucfm.counts.to_vec(), want_c);

        let ui = rt::unique_inverse(&a);
        assert_eq!(ui.values.to_vec(), want_v);
        assert_eq!(ui.inverse_indices.to_vec(), want_inv);
        let uim = a.unique_inverse();
        assert_eq!(uim.values.to_vec(), want_v);
        assert_eq!(uim.inverse_indices.to_vec(), want_inv);
        let uif = rt::unique_inverse_f(&a).unwrap();
        assert_eq!(uif.values.to_vec(), want_v);
        assert_eq!(uif.inverse_indices.to_vec(), want_inv);
        let uifm = a.unique_inverse_f().unwrap();
        assert_eq!(uifm.values.to_vec(), want_v);
        assert_eq!(uifm.inverse_indices.to_vec(), want_inv);

        let ua = rt::unique_all(&a);
        assert_eq!(ua.values.to_vec(), want_v);
        assert_eq!(ua.indices.to_vec(), want_i);
        assert_eq!(ua.inverse_indices.to_vec(), want_inv);
        assert_eq!(ua.counts.to_vec(), want_c);
        let uam = a.unique_all();
        assert_eq!(uam.values.to_vec(), want_v);
        assert_eq!(uam.indices.to_vec(), want_i);
        assert_eq!(uam.inverse_indices.to_vec(), want_inv);
        assert_eq!(uam.counts.to_vec(), want_c);
        let uaf = rt::unique_all_f(&a).unwrap();
        assert_eq!(uaf.values.to_vec(), want_v);
        assert_eq!(uaf.indices.to_vec(), want_i);
        assert_eq!(uaf.inverse_indices.to_vec(), want_inv);
        assert_eq!(uaf.counts.to_vec(), want_c);
        let uafm = a.unique_all_f().unwrap();
        assert_eq!(uafm.values.to_vec(), want_v);
        assert_eq!(uafm.indices.to_vec(), want_i);
        assert_eq!(uafm.inverse_indices.to_vec(), want_inv);
        assert_eq!(uafm.counts.to_vec(), want_c);

        // Struct field access.
        let UniqueCounts { values, counts } = rt::unique_counts(&a);
        assert_eq!(values.to_vec(), want_v);
        assert_eq!(counts.to_vec(), want_c);
        let UniqueInverse { values, inverse_indices } = rt::unique_inverse(&a);
        assert_eq!(values.to_vec(), want_v);
        assert_eq!(inverse_indices.to_vec(), want_inv);
        let UniqueAll { values, indices, inverse_indices, counts } = rt::unique_all(&a);
        assert_eq!(values.to_vec(), want_v);
        assert_eq!(indices.to_vec(), want_i);
        assert_eq!(inverse_indices.to_vec(), want_inv);
        assert_eq!(counts.to_vec(), want_c);

        // Tuple conversions in both directions.
        let (v, c): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = rt::unique_counts(&a).into();
        assert_eq!(v.to_vec(), want_v);
        assert_eq!(c.to_vec(), want_c);
        let back: UniqueCounts<i32, _> = (v, c).into();
        assert_eq!(back.values.to_vec(), want_v);
        assert_eq!(back.counts.to_vec(), want_c);

        let (v, inv): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = rt::unique_inverse(&a).into();
        assert_eq!(v.to_vec(), want_v);
        assert_eq!(inv.to_vec(), want_inv);
        let back: UniqueInverse<i32, _> = (v, inv).into();
        assert_eq!(back.values.to_vec(), want_v);
        assert_eq!(back.inverse_indices.to_vec(), want_inv);

        let (v, i, inv, c): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>, Tensor<usize, _, IxD>, Tensor<usize, _, IxD>) =
            rt::unique_all(&a).into();
        assert_eq!(v.to_vec(), want_v);
        assert_eq!(i.to_vec(), want_i);
        assert_eq!(inv.to_vec(), want_inv);
        assert_eq!(c.to_vec(), want_c);
        let back: UniqueAll<i32, _> = (v, i, inv, c).into();
        assert_eq!(back.values.to_vec(), want_v);
        assert_eq!(back.indices.to_vec(), want_i);
        assert_eq!(back.inverse_indices.to_vec(), want_inv);
        assert_eq!(back.counts.to_vec(), want_c);

        // First-occurrence complex path through the same surface and conversions.
        let zvals = vec![
            Complex::new(2.0_f64, 0.0),
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(0.0, -0.0),
            Complex::new(-0.0, 0.0),
        ];
        let z = rt::asarray((zvals, &device));
        let zr = z.unique_all();
        assert_eq!(zr.values.to_vec(), vec![Complex::new(2.0, 0.0), Complex::new(1.0, 0.0), Complex::new(0.0, -0.0)]);
        assert_eq!(zr.values.to_vec()[2].re.to_bits(), 0.0_f64.to_bits());
        assert_eq!(zr.values.to_vec()[2].im.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(zr.indices.to_vec(), vec![0, 1, 3]);
        assert_eq!(zr.counts.to_vec(), vec![2, 1, 2]);
        assert_eq!(zr.inverse_indices.to_vec(), vec![0, 1, 0, 2, 2]);
        assert_eq!(z.unique_values().to_vec(), zr.values.to_vec());
        assert_eq!(z.unique_counts().counts.to_vec(), zr.counts.to_vec());
        assert_eq!(z.unique_inverse().inverse_indices.to_vec(), zr.inverse_indices.to_vec());
        let zc = rt::unique_counts(&z);
        assert_eq!(zc.values.to_vec(), zr.values.to_vec());
        assert_eq!(zc.counts.to_vec(), zr.counts.to_vec());
        let zi = rt::unique_inverse(&z);
        assert_eq!(zi.values.to_vec(), zr.values.to_vec());
        assert_eq!(zi.inverse_indices.to_vec(), zr.inverse_indices.to_vec());
        let zf = rt::unique_all_f(&z).unwrap();
        assert_eq!(zf.values.to_vec(), zr.values.to_vec());
        assert_eq!(zf.indices.to_vec(), zr.indices.to_vec());
        assert_eq!(zf.inverse_indices.to_vec(), zr.inverse_indices.to_vec());
        assert_eq!(zf.counts.to_vec(), zr.counts.to_vec());
        let (zv, zi_idx, zinv, zcnt): (
            Tensor<Complex<f64>, _, IxD>,
            Tensor<usize, _, IxD>,
            Tensor<usize, _, IxD>,
            Tensor<usize, _, IxD>,
        ) = z.unique_all().into();
        let zback: UniqueAll<Complex<f64>, _> = (zv, zi_idx, zinv, zcnt).into();
        assert_eq!(zback.values.to_vec(), zr.values.to_vec());
        assert_eq!(zback.indices.to_vec(), zr.indices.to_vec());
        assert_eq!(zback.inverse_indices.to_vec(), zr.inverse_indices.to_vec());
        assert_eq!(zback.counts.to_vec(), zr.counts.to_vec());
    }
}
