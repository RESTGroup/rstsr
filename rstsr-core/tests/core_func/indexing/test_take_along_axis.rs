//! take_along_axis tests: NumPy-cited gather contract (TestTakeAlongAxis) + edges.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

/// `true` when the error is an `IndexError` (out-of-range index).
fn is_index_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::IndexError(_))
}

/// `true` when the error is an `InvalidLayout` (shape/broadcast mismatch).
fn is_layout_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_))
}

#[cfg(test)]
mod numpy_take_along_axis {
    use super::*;
    static FUNC: &str = "numpy_take_along_axis";

    #[test]
    fn test_invalid() {
        // numpy: v2.5.2 | lib/tests/test_shape_base.py::TestTakeAlongAxis::test_invalid (L59)
        // bool/float index dtypes and axis=None are type-level or API-level N/A
        // (rstsr indices are `isize`, axis is required); the dimensional and
        // axis-range errors transfer.
        crate::specify_test!("test_invalid");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<f64, _> = rt::ones(([10, 10], &device));
        // not enough indices (0-d index tensor)
        let idx0 = rt::full(([], 1_isize, &device));
        assert!(rt::take_along_axis_f(&a, &idx0, 1).is_err());
        // invalid axis
        let ai = rt::full(([10, 2], 1_isize, &device));
        assert!(rt::take_along_axis_f(&a, &ai, 10).is_err());
    }

    #[test]
    fn test_empty() {
        // numpy: v2.5.2 | lib/tests/test_shape_base.py::TestTakeAlongAxis::test_empty (L78)
        crate::specify_test!("test_empty");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<f64, _> = rt::ones(([3, 4, 5], &device));
        let ai: Tensor<isize, _> = rt::ones(([3, 0, 5], &device));
        let actual = rt::take_along_axis(&a, &ai, 1);
        assert_eq!(actual.shape(), &[3, 0, 5]);
    }

    #[test]
    fn test_broadcast() {
        // numpy: v2.5.2 | lib/tests/test_shape_base.py::TestTakeAlongAxis::test_broadcast (L86)
        // non-indexing dimensions broadcast in both directions: the tensor may
        // own the size-1 dimension (not only the indices).
        crate::specify_test!("test_broadcast");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a: Tensor<f64, _> = rt::ones(([3, 4, 1], &device));
        let ai: Tensor<isize, _> = rt::ones(([1, 2, 5], &device));
        let actual = rt::take_along_axis(&a, &ai, 1);
        assert_eq!(actual.shape(), &[3, 2, 5]);
    }
}

#[cfg(test)]
mod custom_take_along_axis {
    use super::*;
    static FUNC: &str = "custom_take_along_axis";

    #[test]
    fn test_basic_2d_last_axis() {
        // np.take_along_axis([[10,20,30],[40,50,60]], [[2,0],[1,1]], axis=-1)
        // == [[30,10],[50,50]]
        crate::specify_test!("test_basic_2d_last_axis");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
        let idx = rt::tensor_from_nested!([[2_isize, 0], [1, 1]], &device);
        let out = rt::take_along_axis(&a, &idx, -1);
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![30, 10, 50, 50]);
    }

    #[test]
    fn test_axis_0() {
        // gathering along axis 0: out[j, i] = a[indices[j, i], i]
        crate::specify_test!("test_axis_0");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
        let idx = rt::tensor_from_nested!([[1_isize, 0, 1]], &device);
        let out = rt::take_along_axis(&a, &idx, 0);
        assert_eq!(out.shape(), &[1, 3]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![40, 20, 60]);
    }

    #[test]
    fn test_strided_input() {
        crate::specify_test!("test_strided_input");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let at = a.t(); // [[0,3],[1,4],[2,5]]
        let idx = rt::tensor_from_nested!([[1_isize, 0], [0, 1], [1, 1]], &device);
        let out = rt::take_along_axis(&at, &idx, -1);
        assert_eq!(out.shape(), &[3, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![3, 0, 1, 4, 5, 5]);
    }

    #[test]
    fn test_negative_indices() {
        // negatives count from the back (NumPy: [[2,-3],[1,1]] == [[2,0],[1,1]])
        crate::specify_test!("test_negative_indices");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
        let idx = rt::tensor_from_nested!([[2_isize, -3], [1, 1]], &device);
        let out = rt::take_along_axis(&a, &idx, -1);
        assert_eq!(out.reshape([-1]).to_vec(), vec![30, 10, 50, 50]);
    }

    #[test]
    fn test_index_out_of_range() {
        crate::specify_test!("test_index_out_of_range");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
        let idx = rt::tensor_from_nested!([[3_isize, 0]], &device);
        assert!(rt::take_along_axis_f(&a, &idx, -1).is_err());
    }

    #[test]
    fn test_shape_mismatch_outside_axis() {
        // non-broadcast-compatible shapes outside the axis raise (3 vs 2);
        // dim-1 rows would be legal (broadcast per the array-api standard)
        crate::specify_test!("test_shape_mismatch_outside_axis");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
        let idx = rt::tensor_from_nested!([[2_isize, 0, 1], [0, 1, 2], [1, 2, 0]], &device);
        assert!(rt::take_along_axis_f(&a, &idx, -1).is_err());
    }

    #[test]
    fn test_broadcast_indices() {
        // array-api 2025.12: indices broadcast against x outside the axis;
        // output shape follows that broadcasting (NumPy parity)
        crate::specify_test!("test_broadcast_indices");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // np.take_along_axis(arange(12).reshape(3,4), [[3,0]], axis=1)
        // -> [[3,0],[7,4],[11,8]]
        let a = rt::arange((12, &device)).into_shape([3, 4]);
        let idx = rt::tensor_from_nested!([[3_isize, 0]], &device);
        let out = rt::take_along_axis(&a, &idx, -1);
        assert_eq!(out.shape(), &[3, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![3, 0, 7, 4, 11, 8]);
    }

    #[test]
    fn test_transposed_and_broadcast_index_views() {
        // index tensors as views (transposed / broadcast / sliced) are read
        // in logical order, not storage order (external review finding 2)
        crate::specify_test!("test_transposed_and_broadcast_index_views");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((12, &device)).into_shape([3, 4]);
        // transposed index view: idx (4,3) transposed to (3,4); each row of
        // the logical (3,4) index reads column-wise from storage
        // idx_t[i][j] = idx[j][i] = j % 4 (a rotation); numpy reference:
        // np.take_along_axis(a, np.array([[0,0,0],[1,1,1],[2,2,2],[3,3,3]]).T, axis=1)
        let idx_mat = rt::tensor_from_nested!([[0_isize, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], &device);
        let idx_t = idx_mat.t();
        let out = rt::take_along_axis(&a, &idx_t, -1);
        assert_eq!(out.shape(), &[3, 4]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        // broadcast (stride-0) index view: (1,2) -> (3,2)
        let idx_b = rt::tensor_from_nested!([[3_isize, 0]], &device);
        let idx_bc = idx_b.broadcast_to(vec![3, 2]);
        let out = rt::take_along_axis(&a, &idx_bc, -1);
        assert_eq!(out.shape(), &[3, 2]);
        assert_eq!(out.reshape([-1]).to_vec(), vec![3, 0, 7, 4, 11, 8]);
        // sliced index view (non-zero storage offset): (3,4) sliced to (3,2)
        let idx_full =
            rt::tensor_from_nested!([[9_isize, 9, 9, 9], [0_isize, 1, 9, 9], [2, 1, 9, 9], [3, 0, 9, 9]], &device);
        let idx_sliced = idx_full.i((1.., 0..2));
        let out2 = rt::take_along_axis(&a, &idx_sliced, -1);
        assert_eq!(out2.shape(), &[3, 2]);
        // idx rows [0,1],[2,1],[3,0]: a[0,0],a[0,1] | a[1,2],a[1,1] | a[2,3],a[2,0]
        assert_eq!(out2.reshape([-1]).to_vec(), vec![0, 1, 6, 5, 11, 8]);
    }

    #[test]
    fn test_zero_length_axis() {
        // indices with a 0-length indexed axis give an empty output
        crate::specify_test!("test_zero_length_axis");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
        let idx: Tensor<isize, _> = rt::zeros(([2, 0], &device));
        let out = rt::take_along_axis(&a, &idx, -1);
        assert_eq!(out.shape(), &[2, 0]);
    }

    #[test]
    fn test_zero_vs_one_non_axis_broadcast() {
        // A 0-vs-1 pair outside the axis broadcasts to 0, producing an empty
        // output (NumPy/Array-API rules), in either orientation.
        crate::specify_test!("test_zero_vs_one_non_axis_broadcast");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // a (0, 3), idx (1, 2), axis 1 -> (0, 2)
        let a: Tensor<f64, _> = rt::zeros(([0, 3], &device));
        let idx = rt::tensor_from_nested!([[2_isize, 0]], &device);
        let out = rt::take_along_axis(&a, &idx, 1);
        assert_eq!(out.shape(), &[0, 2]);

        // a (2, 0), idx (1, 1), axis 0 -> (1, 0)
        let a0: Tensor<f64, _> = rt::zeros(([2, 0], &device));
        let idx0 = rt::tensor_from_nested!([[0_isize]], &device);
        let out0 = rt::take_along_axis(&a0, &idx0, 0);
        assert_eq!(out0.shape(), &[1, 0]);

        // a (0, 4), idx (1, 2), axis 1 -> (0, 2)
        let a1: Tensor<f64, _> = rt::zeros(([0, 4], &device));
        let idx1 = rt::tensor_from_nested!([[3_isize, 0]], &device);
        assert_eq!(rt::take_along_axis(&a1, &idx1, 1).shape(), &[0, 2]);

        // a (2, 1, 3), idx (2, 0, 2), axis 2 -> (2, 0, 2); the index layout is
        // empty, so no index entry is read.
        let a2: Tensor<f64, _> = rt::zeros(([2, 1, 3], &device));
        let idx2: Tensor<isize, _> = rt::zeros(([2, 0, 2], &device));
        assert_eq!(rt::take_along_axis(&a2, &idx2, 2).shape(), &[2, 0, 2]);

        // Opposite orientation: a (1, 3), idx (0, 2), axis 1 -> (0, 2).
        let a3: Tensor<f64, _> = rt::zeros(([1, 3], &device));
        let idx3: Tensor<isize, _> = rt::zeros(([0, 2], &device));
        assert_eq!(rt::take_along_axis(&a3, &idx3, 1).shape(), &[0, 2]);

        // 3-D non-axis variants in both orientations.
        let a4: Tensor<f64, _> = rt::zeros(([1, 2, 3], &device));
        let idx4: Tensor<isize, _> = rt::zeros(([0, 2, 2], &device));
        assert_eq!(rt::take_along_axis(&a4, &idx4, 2).shape(), &[0, 2, 2]);

        let a5: Tensor<f64, _> = rt::zeros(([2, 0, 3], &device));
        let idx5 = rt::tensor_from_nested!([[[1isize, 0]], [[2, 0]]], &device);
        assert_eq!(rt::take_along_axis(&a5, &idx5, 2).shape(), &[2, 0, 2]);
    }

    #[test]
    fn test_zero_vs_one_validates_indices_and_compatibility() {
        crate::specify_test!("test_zero_vs_one_validates_indices_and_compatibility");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // The result is empty, but the non-empty index tensor still has entries
        // that must be range-checked.
        let a: Tensor<f64, _> = rt::zeros(([0, 3], &device));
        let bad_idx = rt::tensor_from_nested!([[3_isize, 0]], &device);
        let err = rt::take_along_axis_f(&a, &bad_idx, 1).unwrap_err();
        assert!(is_index_error(&err), "out-of-range index on an empty result: expected IndexError, got {err}");

        // 0 vs a non-singleton dim is not broadcast-compatible.
        let bad_shape = rt::tensor_from_nested!([[0_isize, 0], [0, 0]], &device);
        let err = rt::take_along_axis_f(&a, &bad_shape, 1).unwrap_err();
        assert!(is_layout_error(&err), "0-vs-2 rest dim: expected InvalidLayout, got {err}");

        // A non-empty index tensor is validated even when a non-axis 0-vs-1
        // extent makes the result empty.
        let a_opp: Tensor<f64, _> = rt::zeros(([2, 0, 3], &device));
        let bad_opp = rt::tensor_from_nested!([[[3_isize, 0]], [[0, 1]]], &device);
        let err = rt::take_along_axis_f(&a_opp, &bad_opp, 2).unwrap_err();
        assert!(is_index_error(&err), "out-of-range index on an empty 3-D result: expected IndexError, got {err}");
    }
}

#[cfg(test)]
mod arg_overloads {
    use super::*;
    static FUNC: &str = "arg_overloads";

    #[test]
    fn test_take_along_axis_axis_none() {
        // `axis = None` (or `()`) selects the last axis
        crate::specify_test!("test_take_along_axis_axis_none");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device);
        let idx = rt::tensor_from_nested!([[2_isize, 0], [1, 1]], &device);

        assert_equal(a.take_along_axis(&idx, None), a.take_along_axis(&idx, -1), None);
        assert_equal(a.take_along_axis(&idx, ()), a.take_along_axis(&idx, 1), None);
        assert!(a.take_along_axis_f(&idx, None).is_ok());
    }
}
