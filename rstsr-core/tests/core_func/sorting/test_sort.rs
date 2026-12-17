#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod numpy_sort {
    use super::*;
    static FUNC: &str = "numpy_sort";

    #[test]
    fn test_sort_nan_order() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort (L2267)
        // real part: np.sort([nan, 1, 0]) == [nan, 1, 0][::-1] == [0, 1, nan]
        // (NaN sorts to the END of the ascending order)
        crate::specify_test!("test_sort_nan_order");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([f64::NAN, 1.0, 0.0], &device);
        let v = a.sort(()).to_vec();
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], 1.0);
        assert!(v[2].is_nan());
    }

    #[test]
    fn test_sort_unsigned() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_unsigned (L2301)
        // a = arange(101); b = a[::-1]; sort(b) == a
        crate::specify_test!("test_sort_unsigned");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((101, &device));
        let b = rt::flip(&a, 0);
        assert_equal(rt::sort(&b, ()), &a, None);
    }

    #[test]
    fn test_sort_2d_axis() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_axis (L2426)
        // sorting is per-line along the given axis
        // np.sort([[3, 1, 2], [6, 4, 5]], axis=0) == [[3, 1, 2], [6, 4, 5]]
        // np.sort(..., axis=1) == [[1, 2, 3], [4, 5, 6]]
        crate::specify_test!("test_sort_2d_axis");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[3, 1, 2], [6, 4, 5]], &device);
        let expected0 = rt::tensor_from_nested!([[3, 1, 2], [6, 4, 5]], &device);
        assert_equal(rt::sort(&a, 0), &expected0, None);
        let expected1 = rt::tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device);
        assert_equal(rt::sort(&a, 1), &expected1, None);
        let expected_last = rt::tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device);
        assert_equal(rt::sort(&a, ()), &expected_last, None);
    }

    #[test]
    fn test_sort_descending() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_descending_floats
        // (L2842) np.sort(a, descending=True) reverses value order but keeps NaN last
        // (numpy_tag.h: "NaN sorts to the end in reverse too")
        crate::specify_test!("test_sort_descending");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // np.sort([3, nan, 1, 2], descending=True) -> [3, 2, 1, nan]
        let a = rt::tensor_from_nested!([3.0, f64::NAN, 1.0, 2.0], &device);
        let v = a.sort((0, true)).to_vec();
        assert_eq!(v[..3], [3.0, 2.0, 1.0]);
        assert!(v[3].is_nan());

        // np.sort([3, nan, 1, 2]) -> [1, 2, 3, nan]
        let v = a.sort(()).to_vec();
        assert_eq!(v[..3], [1.0, 2.0, 3.0]);
        assert!(v[3].is_nan());
    }

    #[test]
    fn test_sort_signed_negatives() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_signed (L2316)
        // signed values incl. negatives keep numeric order
        crate::specify_test!("test_sort_signed_negatives");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([-5_i32, 3, 0, -1, 7], &device);
        let expected = rt::tensor_from_nested!([-5, -1, 0, 3, 7], &device);
        assert_equal(a.sort(()), &expected, None);
    }
}

#[cfg(test)]
mod numpy_sort_descending {
    use super::*;
    static FUNC: &str = "numpy_sort_descending";

    #[test]
    fn test_sort_descending_signed() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_descending_signed
        // (L2826) ascending input [-51, 50); ascending sort is the identity, descending
        // is its reverse (no NaNs). `stable` does not change distinct values.
        crate::specify_test!("test_sort_descending_signed");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((-51, 50, &device));
        assert_equal(rt::sort(&a, (0, false)), &a, None);
        let rev = rt::flip(&a, 0);
        assert_equal(rt::sort(&a, (0, true)), &rev, None);
        assert_equal(rt::sort(&a, (0, true, true)), &rev, None);
    }

    #[test]
    fn test_sort_descending_unsigned() {
        // numpy: v2.5.2 |
        // _core/tests/test_multiarray.py::TestMethods::test_sort_descending_unsigned (L2833)
        crate::specify_test!("test_sort_descending_unsigned");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<u32, _> = rt::arange((0_u32, 101, &device));
        assert_equal(rt::sort(&a, (0, false)), &a, None);
        assert_equal(rt::sort(&a, (0, true)), rt::flip(&a, 0), None);
    }

    #[test]
    fn test_sort_descending_floats() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_descending_floats
        // (L2842) NaNs sort to the END in both directions.
        crate::specify_test!("test_sort_descending_floats");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let mut v = rt::arange((-50.0_f64, 50.0, &device)).to_vec(); // 100 values
        for i in (0..v.len()).step_by(10) {
            v[i] = f64::NAN;
        }
        let a = rt::asarray((v, &device));

        let asc = rt::sort(&a, ()).to_vec();
        let desc = rt::sort(&a, (0, true)).to_vec();
        assert_eq!(asc.iter().filter(|x| x.is_nan()).count(), 10);
        assert!(asc[..90].windows(2).all(|w| w[0] <= w[1]));
        assert!(asc[90..].iter().all(|x| x.is_nan()));
        assert!(desc[..90].windows(2).all(|w| w[0] >= w[1]));
        assert!(desc[90..].iter().all(|x| x.is_nan()));
        // descending finite part is the reverse of the ascending finite part
        assert_eq!(desc[..90], asc[..90].iter().rev().cloned().collect::<Vec<_>>());
    }

    #[test]
    fn test_sort_size_0() {
        // numpy: v2.5.2 | _core/tests/test_multiarray.py::TestMethods::test_sort_size_0 (L2442)
        crate::specify_test!("test_sort_size_0");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<f64, _> = rt::zeros(([0], &device));
        assert_eq!(rt::sort(&a, ()).shape(), &[0]);
    }
}

#[cfg(test)]
mod custom_sort {
    use super::*;
    use num::Complex;
    static FUNC: &str = "custom_sort";

    #[test]
    fn test_stability_ties() {
        // stable sort: ties keep input order; verified through argsort
        // companion (values equal, indices ascending among ties)
        crate::specify_test!("test_stability_ties");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // values [2, 1, 1, 0]: ascending ties are the two 1s in input order
        let a = rt::tensor_from_nested!([2_i32, 1, 1, 0], &device);
        let expected = rt::tensor_from_nested!([3_usize, 1, 2, 0], &device);
        assert_equal(rt::argsort(&a, ()), &expected, None);

        // descending: value comparison flips, ties still input order
        let expected = rt::tensor_from_nested!([0_usize, 1, 2, 3], &device);
        assert_equal(rt::argsort(&a, (0, true)), &expected, None);

        // float NaN payloads and ties keep first-seen order and exact bits in
        // both directions: 1.0 first, then the NaNs in input-position order.
        let nan_pos = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_neg = f64::from_bits(0xfff8_0000_0000_0002);
        let f = rt::asarray((vec![nan_pos, 1.0_f64, nan_neg, f64::NAN], &device));
        assert_eq!(rt::argsort(&f, (0, false)).to_vec(), vec![1, 0, 2, 3]);
        assert_eq!(rt::argsort(&f, (0, true)).to_vec(), vec![1, 0, 2, 3]);
        let bits_of = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits_of(&rt::sort(&f, (0, false)).to_vec()), vec![
            1.0_f64.to_bits(),
            nan_pos.to_bits(),
            nan_neg.to_bits(),
            f64::NAN.to_bits(),
        ]);
        assert_eq!(bits_of(&rt::sort(&f, (0, true)).to_vec()), vec![
            1.0_f64.to_bits(),
            nan_pos.to_bits(),
            nan_neg.to_bits(),
            f64::NAN.to_bits(),
        ]);
    }

    #[test]
    fn test_signed_zero_equal() {
        // -0.0 == 0.0 in the sort order; first-seen order and signed bits are
        // preserved in both directions.
        crate::specify_test!("test_signed_zero_equal");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([1.0_f64, -0.0, -1.0, 0.0], &device);
        let out = a.sort(());
        let v = out.to_vec();
        assert_eq!(v, [-1.0, -0.0, 0.0, 1.0]);
        assert_eq!(v[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(v[2].to_bits(), 0.0_f64.to_bits());
        assert_eq!(a.argsort(()).to_vec(), vec![2, 1, 3, 0]);

        let out_d = a.sort((0, true));
        let vd = out_d.to_vec();
        assert_eq!(vd, [1.0, -0.0, 0.0, -1.0]);
        assert_eq!(vd[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(vd[2].to_bits(), 0.0_f64.to_bits());
        assert_eq!(a.argsort((0, true)).to_vec(), vec![0, 1, 3, 2]);
    }

    #[test]
    fn test_strided_input() {
        // transposed, negative-stride and broadcast views keep logical
        // positions for ties and argsort.
        crate::specify_test!("test_strided_input");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let at = a.t(); // shape [3, 2], rows are [0, 3], [1, 4], [2, 5]
        let expected = rt::tensor_from_nested!([[0, 3], [1, 4], [2, 5]], &device);
        assert_equal(rt::sort(&at, ()), &expected, None);

        // negative stride along the sorted axis
        let b = rt::tensor_from_nested!([[5_i32, 2, 4], [1, 3, 0]], &device);
        let flipped = rt::flip(&b, 1); // [[4, 2, 5], [0, 3, 1]]
        let expected_flip = rt::tensor_from_nested!([[2, 4, 5], [0, 1, 3]], &device);
        let expected_flip_idx = rt::tensor_from_nested!([[1, 0, 2], [0, 2, 1]], &device);
        assert_equal(rt::sort(&flipped, 1), &expected_flip, None);
        assert_equal(rt::argsort(&flipped, 1), &expected_flip_idx, None);

        // stride-0 broadcast along the sorted axis and along the rest axes
        let row = rt::tensor_from_nested!([3_i32, 1, 2], &device);
        let bc = rt::broadcast_to(&row, vec![2, 3]);
        let expected_bc = rt::tensor_from_nested!([[1, 2, 3], [1, 2, 3]], &device);
        let expected_bc_idx = rt::tensor_from_nested!([[0, 0, 0], [1, 1, 1]], &device);
        assert_equal(rt::sort(&bc, 1), &expected_bc, None);
        assert_equal(rt::argsort(&bc, 0), &expected_bc_idx, None);

        let col = rt::tensor_from_nested!([[3_i32], [1], [2]], &device);
        let bc_col = rt::broadcast_to(&col, vec![3, 2]);
        let expected_col = rt::tensor_from_nested!([[1, 1], [2, 2], [3, 3]], &device);
        assert_equal(rt::sort(&bc_col, 0), &expected_col, None);
    }

    #[test]
    fn test_axis_none_of_shape() {
        // output shape equals input shape for any axis choice
        crate::specify_test!("test_axis_none_of_shape");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((24, &device)).into_shape([2, 3, 4]);
        for axis in [-3_isize, -2, -1, 0, 1, 2] {
            let out = a.sort(axis);
            assert_eq!(out.shape(), a.shape());
        }
    }

    #[test]
    fn test_output_layout_default_order() {
        // output is contiguous in the device default order
        crate::specify_test!("test_output_layout_default_order");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let out = a.sort(1);
        assert!(out.c_contig());
        assert!(a.argsort(1).c_contig());

        let mut device_f = TESTCFG.device.clone();
        device_f.set_default_order(ColMajor);
        let a_f = rt::arange((6, &device_f)).into_shape([2, 3]);
        let out_f = a_f.sort(1);
        assert!(out_f.f_contig());
        assert!(a_f.argsort(1).f_contig());
    }

    #[test]
    fn test_bool_and_int_dtypes() {
        // bool sorts False < True; ints sort numerically
        crate::specify_test!("test_bool_and_int_dtypes");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([true, false, true], &device);
        assert_eq!(a.sort(()).to_vec(), vec![false, true, true]);
    }

    #[test]
    fn test_axis_out_of_range() {
        crate::specify_test!("test_axis_out_of_range");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        assert!(a.sort_f(2).is_err());
        assert!(a.sort_f(-3).is_err());
    }

    #[test]
    fn test_empty_rest_dim() {
        // a zero-sized dimension OUTSIDE the sorted axis: no lines to sort,
        // empty output (np.sort(np.zeros((3, 0)), axis=0) has shape (3, 0))
        crate::specify_test!("test_empty_rest_dim");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<f64, _> = rt::zeros(([3, 0], &device));
        let out = a.sort(0);
        assert_eq!(out.shape(), &[3, 0]);

        let idx = rt::argsort(&a, 0);
        assert_eq!(idx.shape(), &[3, 0]);

        // zero-sized sorted axis is also an empty result
        let b: Tensor<f64, _> = rt::zeros(([2, 0], &device));
        let out = b.sort(1);
        assert_eq!(out.shape(), &[2, 0]);
    }

    #[test]
    fn test_negative_axis_values() {
        // negative axes normalize to the same result as positive
        crate::specify_test!("test_negative_axis_values");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[3, 1, 2], [6, 4, 5]], &device);
        assert_equal(a.sort(-1), a.sort(1), None);
        assert_equal(a.sort(-2), a.sort(0), None);
    }

    #[test]
    fn test_complex_declined() {
        // complex sort/argsort declined at the tensor layer (array-api
        // restricts sorting to real-valued dtypes); escape hatch sort_custom
        crate::specify_test!("test_complex_declined");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::asarray((vec![Complex::new(1.0_f64, 2.0), Complex::new(0.0, 1.0)], &device));
        assert!(a.sort_f(()).is_err());
        assert!(a.argsort_f(()).is_err());
    }
}

#[cfg(test)]
mod arg_overloads {
    use super::*;
    static FUNC: &str = "arg_overloads";

    #[test]
    fn test_sort_args_forms() {
        // `SortArgs` overloads: tuple / axis / descending / () / None
        crate::specify_test!("test_sort_args_forms");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([3, 1, 2], &device);
        let ascending = vec![1, 2, 3];
        let descending = vec![3, 2, 1];

        assert_eq!(a.sort(()).to_vec(), ascending);
        assert_eq!(a.sort(0).to_vec(), ascending);
        assert_eq!(a.sort(true).to_vec(), descending);
        assert_eq!(a.sort((0, true)).to_vec(), descending);
        assert_eq!(a.sort((0, true, false)).to_vec(), descending);
        assert_eq!(a.sort(None).to_vec(), ascending);
        assert_eq!(rt::sort(&a, ()).to_vec(), ascending);
        assert_eq!(rt::sort_f(&a, (0, true)).unwrap().to_vec(), descending);
        // custom-comparator overload assertions live in the CPU-only
        // `test_sort_custom.rs` file; plain argsort overloads stay shared.
        assert_eq!(a.argsort((0, false, false)).to_vec(), vec![1, 2, 0]);
        assert_eq!(a.argsort(None).to_vec(), vec![1, 2, 0]);
    }
}
