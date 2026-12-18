//! Custom tests for whole-tensor assignment (`assign` / `assign_f`).
//!
//! These cases pin the destination-bound broadcast contract, including the
//! order-specific frontier normalization of rank-adding unit source axes and
//! the no-write/layout invariants for rejected assignments.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

/// `true` when the error is an `InvalidLayout` error.
fn is_layout_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_))
}

/// Device clone with the requested default order.
fn dev(order: FlagOrder) -> DeviceType {
    let mut device = TESTCFG.device.clone();
    device.set_default_order(order);
    device
}

/// Logical row-major values of a dynamic tensor, independent of its memory layout.
fn logical<T: Clone + Copy>(tensor: &Tensor<T, DeviceType, IxD>) -> Vec<T> {
    let shape = tensor.shape().clone();
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    let mut idx = vec![0_usize; shape.len()];
    for _ in 0..n {
        out.push(tensor.i(idx.clone()).to_scalar());
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Assert that `a.assign_f(b)` is accepted, leaves the stored destination
/// layout/storage unchanged, and writes the expected logical values.
fn check_accepted(a: &mut Tensor<i32, DeviceType, IxD>, b: &Tensor<i32, DeviceType, IxD>, expected: &[i32]) {
    let before_layout = a.layout().clone();
    let before_len = a.raw().len();
    a.assign_f(b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
    assert_eq!(a.layout(), &before_layout, "accepted assignment changed the destination layout");
    assert_eq!(a.raw().len(), before_len, "accepted assignment changed the destination storage length");
    assert_eq!(logical(a), expected, "unexpected assigned values");
}

/// Assert that `a.assign_f(b)` is rejected with `InvalidLayout`, the error
/// message contains `message_part`, and neither values nor layout/storage change.
fn check_rejected(a: &mut Tensor<i32, DeviceType, IxD>, b: &Tensor<i32, DeviceType, IxD>, message_part: &str) {
    let before = logical(a);
    let before_layout = a.layout().clone();
    let before_len = a.raw().len();
    let err = a.assign_f(b).expect_err("assignment should be rejected");
    assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    let message = format!("{err}");
    assert!(message.contains(message_part), "error message {message:?} should contain {message_part:?}");
    assert_eq!(a.layout(), &before_layout, "rejected assignment changed the destination layout");
    assert_eq!(a.raw().len(), before_len, "rejected assignment changed the destination storage length");
    assert_eq!(logical(a), before, "rejected assignment wrote into the destination");
}

#[cfg(test)]
/// Static-rank rejection helpers for `Ix2`, `Ix1`, `Ix<0>`.
fn check_static_ix2_rejected(
    a: &mut Tensor<i32, DeviceType, Ix2>,
    b: &Tensor<i32, DeviceType, IxD>,
    message_part: &str,
) {
    let before = logical(&a.to_dyn().to_owned());
    let before_layout = a.layout().clone();
    let before_len = a.raw().len();
    let err = a.assign_f(b).expect_err("assignment should be rejected");
    assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    let message = format!("{err}");
    assert!(message.contains(message_part), "error message {message:?} should contain {message_part:?}");
    assert_eq!(a.layout(), &before_layout);
    assert_eq!(a.raw().len(), before_len);
    assert_eq!(logical(&a.to_dyn().to_owned()), before);
}

fn check_static_ix1_rejected(
    a: &mut Tensor<i32, DeviceType, Ix1>,
    b: &Tensor<i32, DeviceType, IxD>,
    message_part: &str,
) {
    let before = logical(&a.to_dyn().to_owned());
    let before_layout = a.layout().clone();
    let before_len = a.raw().len();
    let err = a.assign_f(b).expect_err("assignment should be rejected");
    assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    let message = format!("{err}");
    assert!(message.contains(message_part), "error message {message:?} should contain {message_part:?}");
    assert_eq!(a.layout(), &before_layout);
    assert_eq!(a.raw().len(), before_len);
    assert_eq!(logical(&a.to_dyn().to_owned()), before);
}

fn check_static_ix0_rejected(
    a: &mut Tensor<i32, DeviceType, Ix<0>>,
    b: &Tensor<i32, DeviceType, IxD>,
    message_part: &str,
) {
    let before = a.to_scalar();
    let before_layout = a.layout().clone();
    let before_len = a.raw().len();
    let err = a.assign_f(b).expect_err("assignment should be rejected");
    assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    let message = format!("{err}");
    assert!(message.contains(message_part), "error message {message:?} should contain {message_part:?}");
    assert_eq!(a.layout(), &before_layout);
    assert_eq!(a.raw().len(), before_len);
    assert_eq!(a.to_scalar(), before);
}

mod custom_assignment {
    use super::*;
    static FUNC: &str = "custom_assignment";

    #[test]
    fn test_row_major_frontier_normalization() {
        crate::specify_test!("test_row_major_frontier_normalization");
        let device = dev(RowMajor);

        // NumPy legacy leading-unit strip: [2,3] <- [1,2,3]
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);

        // Two leading unit axes are stripped: [2,3] <- [1,1,2,3]
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[[10, 20, 30], [40, 50, 60]]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);

        // Strip leading 1, then broadcast the remaining [2,1] to [2,3].
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20]]], &device);
        check_accepted(&mut a, &b, &[10, 10, 10, 20, 20, 20]);

        // RowMajor lower-rank broadcasting (non-rank-adding): [2,3] <- [3]
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([10, 20, 30], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 10, 20, 30]);

        // Static/dynamic improvement: [3] <- [1,3] and [1,1,3] trim the leading units.
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[10, 20, 30]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30]);
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[[10, 20, 30]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30]);

        // Empty destinations only accept destination-bound post-trim broadcasts.
        let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b: Tensor<i32, _> = rt::zeros(([1, 0, 2], &device));
        check_accepted(&mut a, &b, &[]);
        let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b: Tensor<i32, _> = rt::zeros(([1, 1, 0, 2], &device));
        check_accepted(&mut a, &b, &[]);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([[[10], [20]]], &device);
        check_accepted(&mut a, &b, &[]);
    }

    #[test]
    fn test_col_major_frontier_normalization() {
        crate::specify_test!("test_col_major_frontier_normalization");
        let device = dev(ColMajor);

        // ColMajor aligns from the first axis, so rank-adding unit axes are
        // stripped from the trailing end.
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);

        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[[10]], [[20]], [[30]]], [[[40]], [[50]], [[60]]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);

        // Mirrored shape: [3,2] <- [3,2,1,1]
        let mut a: Tensor<i32, _> = rt::zeros(([3, 2], &device));
        let b = rt::tensor_from_nested!([[[[10]], [[20]]], [[[30]], [[40]]], [[[50]], [[60]]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);

        // ColMajor lower-rank broadcasting: [2,3] <- [2] repeats along columns.
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_accepted(&mut a, &b, &[10, 10, 10, 20, 20, 20]);

        // [2,1] <- [2] is destination-bound under ColMajor.
        let mut a: Tensor<i32, _> = rt::zeros(([2, 1], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_accepted(&mut a, &b, &[10, 20]);

        // [3] <- [3,1] and [3] <- [3,1,1] trim trailing unit axes.
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[10], [20], [30]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30]);
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[[10]], [[20]], [[30]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30]);

        // Empty destinations.
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([[[10]], [[20]]], &device);
        check_accepted(&mut a, &b, &[]);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_accepted(&mut a, &b, &[]);
    }

    #[test]
    fn test_wrong_frontier_and_enlarging_rejected() {
        crate::specify_test!("test_wrong_frontier_and_enlarging_rejected");

        for order in [RowMajor, ColMajor] {
            let device = dev(order);

            // Destination enlargement/aliasing: [2,1] <- [2,2].
            // Old code wrote four aliased values; the fix rejects without writing.
            let mut a: Tensor<i32, _> = rt::zeros(([2, 1], &device));
            let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");

            // [2,1] <- [2] under RowMajor enlarges the second axis; under
            // ColMajor it is destination-bound.
            let mut a: Tensor<i32, _> = rt::zeros(([2, 1], &device));
            let b = rt::tensor_from_nested!([10, 20], &device);
            if order == RowMajor {
                check_rejected(&mut a, &b, "cannot assign source shape");
            } else {
                check_accepted(&mut a, &b, &[10, 20]);
            }
        }

        // Source [2,2] is incompatible with destination [2,3]: broadcast failure.
        for order in [RowMajor, ColMajor] {
            let device = dev(order);
            let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
            let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
            check_rejected(&mut a, &b, "Broadcasting failed.");
        }

        // RowMajor [2] <- [1,2,1] trims to [2,1] and enlarges; ColMajor strips
        // the trailing 1 to [1,2] and also enlarges; both are rejected.
        for order in [RowMajor, ColMajor] {
            let device = dev(order);
            let mut a: Tensor<i32, _> = rt::zeros(([2], &device));
            let b = rt::tensor_from_nested!([[[10], [20]]], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");
        }

        // ColMajor [2,3] <- [1,2,1] strips the trailing unit to [1,2], which
        // cannot broadcast to [2,3] under first-axis alignment.
        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20]]], &device);
        check_rejected(&mut a, &b, "Broadcasting failed.");

        // RowMajor rejects trailing rank-adding units.
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
        check_rejected(&mut a, &b, "Broadcasting failed."); // [2,3] <- [2,3,1] Row

        // The enlargement cases below are red on the old code: it accepted the
        // enlarged result layout and aliased into the destination.
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[[10]], [[20]], [[30]]], [[[40]], [[50]], [[60]]]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape"); // [2,3] <- [2,3,1,1]

        let mut a: Tensor<i32, _> = rt::zeros(([3, 2], &device));
        let b = rt::tensor_from_nested!([[[[10]], [[20]]], [[[30]], [[40]]], [[[50]], [[60]]]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape"); // [3,2] <- [3,2,1,1]

        // RowMajor post-trim enlargement: [1,3] <- [1,2,3] trims to [2,3], which
        // does not equal the destination shape [1,3].
        let mut a: Tensor<i32, _> = rt::zeros(([1, 3], &device));
        let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape");

        // [2,1] <- [1,2,2] trims to [2,2] under RowMajor and stays rank 3 under ColMajor;
        // both orders reject the resulting non-destination-bound broadcast.
        for order in [RowMajor, ColMajor] {
            let device = dev(order);
            let mut a: Tensor<i32, _> = rt::zeros(([2, 1], &device));
            let b = rt::tensor_from_nested!([[[10, 20], [30, 40]]], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");
        }

        // RowMajor [3] <- [3,1] broadcast result is [3,3] and is rejected; ColMajor accepts.
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[10], [20], [30]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape");
        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[10], [20], [30]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30]);

        // ColMajor [3] <- [1,3] broadcast result is [3,3] and is rejected; RowMajor accepts.
        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[10, 20, 30]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape");
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([3], &device));
        let b = rt::tensor_from_nested!([[10, 20, 30]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30]);

        // RowMajor [2,3] <- [1,2,3] is accepted; ColMajor fails broadcasting.
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);
        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        check_rejected(&mut a, &b, "Broadcasting failed.");

        // ColMajor [2,3] <- [1,1,2,3] currently aliases 36 writes into 6 cells.
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[[10, 20, 30], [40, 50, 60]]]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape");

        // ColMajor [2,3] <- [2,3,1] is accepted; RowMajor fails broadcasting.
        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
        check_accepted(&mut a, &b, &[10, 20, 30, 40, 50, 60]);
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
        check_rejected(&mut a, &b, "Broadcasting failed.");
    }

    #[test]
    fn test_empty_destination_matrix() {
        crate::specify_test!("test_empty_destination_matrix");

        for order in [RowMajor, ColMajor] {
            let device = dev(order);

            // [0,2] <- [0,1,2]: old code accepted zero writes with a mismatched
            // result rank; the destination-bound rule rejects it in both orders.
            let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
            let b: Tensor<i32, _> = rt::zeros(([0, 1, 2], &device));
            check_rejected(&mut a, &b, "cannot assign source shape");

            // [0,2] <- [0,3] and [0,2] <- [2,2] fail broadcasting.
            let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
            let b: Tensor<i32, _> = rt::zeros(([0, 3], &device));
            check_rejected(&mut a, &b, "Broadcasting failed.");
            let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
            let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
            check_rejected(&mut a, &b, "Broadcasting failed.");

            // Empty destination accepts destination-bound broadcasts under either order.
            let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
            let b = rt::tensor_from_nested!([[10, 20]], &device);
            check_accepted(&mut a, &b, &[]);
            let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
            let b = rt::tensor_from_nested!([[10], [20]], &device);
            check_accepted(&mut a, &b, &[]);
        }

        // Lower-rank empty-destination broadcasts are order-specific:
        // [0,2] <- [2] is RowMajor-only, [2,0] <- [2] is ColMajor-only.
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_accepted(&mut a, &b, &[]);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_rejected(&mut a, &b, "Broadcasting failed.");
        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_rejected(&mut a, &b, "Broadcasting failed.");
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_accepted(&mut a, &b, &[]);

        // RowMajor [0,2] <- [1,0,2] and ColMajor [2,0] <- [2,1,1] are
        // destination-bound, while the other order rejects or fails broadcasting.
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b: Tensor<i32, _> = rt::zeros(([1, 0, 2], &device));
        check_accepted(&mut a, &b, &[]);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([[[10]], [[20]]], &device);
        check_rejected(&mut a, &b, "cannot assign source shape"); // [2,0] <- [2,1,1] Row

        let device = dev(ColMajor);
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([[[10]], [[20]]], &device);
        check_accepted(&mut a, &b, &[]); // [2,0] <- [2,1,1] Col
        let mut a: Tensor<i32, _> = rt::zeros(([0, 2], &device));
        let b: Tensor<i32, _> = rt::zeros(([1, 0, 2], &device));
        check_rejected(&mut a, &b, "Broadcasting failed."); // [0,2] <- [1,0,2] Col
        let mut a: Tensor<i32, _> = rt::zeros(([2, 0], &device));
        let b = rt::tensor_from_nested!([[[10], [20]]], &device);
        check_rejected(&mut a, &b, "Broadcasting failed."); // [2,0] <- [1,2,1] Col
    }

    #[test]
    fn test_zero_dimensional_destination_matrix() {
        crate::specify_test!("test_zero_dimensional_destination_matrix");

        for order in [RowMajor, ColMajor] {
            let device = dev(order);

            // [] <- [1] and [] <- [1,1] are accepted in both orders (the 0-d
            // `fill_zeros` source [1] relies on this).
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::tensor_from_nested!([7], &device);
            check_accepted(&mut a, &b, &[7]);
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::tensor_from_nested!([[7]], &device);
            check_accepted(&mut a, &b, &[7]);

            // Same-shape 0-d assignment.
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::asarray((9i32, &device));
            check_accepted(&mut a, &b, &[9]);

            // [] <- [2], [] <- [1,2], [] <- [2,1], [] <- [1,2,1]: old code wrote
            // aliased values into the single scalar; now rejected without writes.
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::tensor_from_nested!([10, 20], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::tensor_from_nested!([[10, 20]], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::tensor_from_nested!([[10], [20]], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");
            let mut a: Tensor<i32, _> = rt::asarray((0i32, &device));
            let b = rt::tensor_from_nested!([[[10], [20]]], &device);
            check_rejected(&mut a, &b, "cannot assign source shape");
        }
    }

    #[test]
    fn test_static_rank_destinations() {
        crate::specify_test!("test_static_rank_destinations");

        // Valid normalized sources now convert into the static destination rank
        // and succeed (the old code failed with an empty InvalidLayout error).
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        let before_layout = a.layout().clone();
        let before_len = a.raw().len();
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(a.layout(), &before_layout);
        assert_eq!(a.raw().len(), before_len);
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30, 40, 50, 60]);

        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[[10, 20, 30], [40, 50, 60]]]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30, 40, 50, 60]);

        let mut a: Tensor<i32, _, Ix1> = rt::zeros(([3], &device)).into_dim::<Ix1>();
        let b = rt::tensor_from_nested!([[10, 20, 30]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30]);

        let mut a: Tensor<i32, _, Ix<0>> = rt::asarray((0i32, &device)).into_dim::<Ix<0>>();
        let b = rt::tensor_from_nested!([7], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(a.to_scalar(), 7);

        let mut a: Tensor<i32, _, Ix<0>> = rt::asarray((0i32, &device)).into_dim::<Ix<0>>();
        let b = rt::tensor_from_nested!([[7]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(a.to_scalar(), 7);

        let device = dev(ColMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30, 40, 50, 60]);

        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[[10]], [[20]], [[30]]], [[[40]], [[50]], [[60]]]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30, 40, 50, 60]);

        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([3, 2], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[[10]], [[20]]], [[[30]], [[40]]], [[[50]], [[60]]]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30, 40, 50, 60]);

        let mut a: Tensor<i32, _, Ix1> = rt::zeros(([3], &device)).into_dim::<Ix1>();
        let b = rt::tensor_from_nested!([[10], [20], [30]], &device);
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20, 30]);

        // Invalid static destinations: old code either aliased (Ix2 [2,1] <- [2,2])
        // or failed with an empty conversion error; the fix returns a descriptive
        // destination-bound InvalidLayout before conversion.
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 1], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape");

        let device = dev(ColMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 1], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape");

        let device = dev(RowMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 1], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10, 20], [30, 40]]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape"); // [2,1] <- [1,2,2] Row

        let device = dev(ColMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 1], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10, 20], [30, 40]]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape"); // [2,1] <- [1,2,2] Col

        let device = dev(RowMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 1], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape"); // [2,1] <- [2] Row

        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([1, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape"); // [1,3] <- [1,2,3] Row

        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[[10]], [[20]], [[30]]], [[[40]], [[50]], [[60]]]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape"); // [2,3] <- [2,3,1,1]
                                                                             // Row

        let mut a: Tensor<i32, _, Ix1> = rt::zeros(([3], &device)).into_dim::<Ix1>();
        let b = rt::tensor_from_nested!([[10], [20], [30]], &device);
        check_static_ix1_rejected(&mut a, &b, "cannot assign source shape"); // [3] <- [3,1] Row

        let mut a: Tensor<i32, _, Ix<0>> = rt::asarray((0i32, &device)).into_dim::<Ix<0>>();
        let b = rt::tensor_from_nested!([10, 20], &device);
        check_static_ix0_rejected(&mut a, &b, "cannot assign source shape"); // [] <- [1,2] Row

        let device = dev(ColMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[[10, 20, 30], [40, 50, 60]]]], &device);
        check_static_ix2_rejected(&mut a, &b, "cannot assign source shape"); // [2,3] <- [1,1,2,3]
                                                                             // Col

        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 1], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([10, 20], &device);
        let before_layout = a.layout().clone();
        let before_len = a.raw().len();
        a.assign_f(&b).unwrap_or_else(|err| panic!("assignment should be accepted: {err}"));
        assert_eq!(a.layout(), &before_layout);
        assert_eq!(a.raw().len(), before_len);
        assert_eq!(logical(&a.to_dyn().to_owned()), vec![10, 20]); // [2,1] <- [2] Col

        // Incompatible static broadcasts keep the existing broadcast error.
        for order in [RowMajor, ColMajor] {
            let device = dev(order);
            let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
            let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
            check_static_ix2_rejected(&mut a, &b, "Broadcasting failed."); // [2,3] <- [2,2]
        }
        let device = dev(RowMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([2, 3], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10, 20], [30, 40]]], &device);
        check_static_ix2_rejected(&mut a, &b, "Broadcasting failed."); // [2,3] <- [1,2,2] Row

        let device = dev(ColMajor);
        let mut a: Tensor<i32, _, Ix2> = rt::zeros(([3, 2], &device)).into_dim::<Ix2>();
        let b = rt::tensor_from_nested!([[[10, 20], [30, 40], [50, 60]]], &device);
        check_static_ix2_rejected(&mut a, &b, "Broadcasting failed."); // [3,2] <- [1,3,2] Col
    }

    #[test]
    fn test_destination_views_and_broadcast_sources() {
        crate::specify_test!("test_destination_views_and_broadcast_sources");
        let device = dev(RowMajor);

        // Offset/strided destination view: valid broadcast and layout preservation.
        let mut base = rt::arange((24, &device)).into_shape([4, 6]);
        let base_layout = base.layout().clone();
        {
            let mut view = base.i_mut((slice!(1, 3), slice!(2, 5)));
            assert_eq!(view.shape(), &[2, 3]);
            let view_layout = view.layout().clone();
            let b = rt::tensor_from_nested!([10, 20, 30], &device);
            view.assign_f(&b).unwrap();
            assert_eq!(view.layout(), &view_layout);
        }
        assert_eq!(base.layout(), &base_layout);
        assert_eq!(logical(&base), vec![
            0, 1, 2, 3, 4, 5, 6, 7, 10, 20, 30, 11, 12, 13, 10, 20, 30, 17, 18, 19, 20, 21, 22, 23
        ]);

        // Negative-stride destination view: reversed rows of a [3,2] base.
        let mut base = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &device);
        {
            let mut view = base.i_mut((slice!(None, None, -1), ..));
            assert_eq!(view.shape(), &[3, 2]);
            let view_layout = view.layout().clone();
            let b = rt::tensor_from_nested!([[10, 20], [30, 40], [50, 60]], &device);
            view.assign_f(&b).unwrap();
            assert_eq!(view.layout(), &view_layout);
        }
        assert_eq!(logical(&base), vec![50, 60, 30, 40, 10, 20]);

        // Source view with offset and negative stride is read in place.
        let base = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5], [6, 7, 8]], &device);
        let src = base.i((slice!(None, None, -1), slice!(1, 3)));
        assert_eq!(src.shape(), &[3, 2]);
        assert_eq!(src.stride(), &[-3, 1]);
        let mut dst: Tensor<i32, _> = rt::zeros(([3, 2], &device));
        let dst_layout = dst.layout().clone();
        dst.assign_f(&src).unwrap();
        assert_eq!(dst.layout(), &dst_layout);
        assert_eq!(logical(&dst), vec![7, 8, 4, 5, 1, 2]);

        // Transposed owned destination: shape [3,2], source [2] broadcasts per column.
        let base = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let mut transposed = base.transpose([1, 0]).to_owned();
        let transposed_layout = transposed.layout().clone();
        let b = rt::tensor_from_nested!([10, 20], &device);
        transposed.assign_f(&b).unwrap();
        assert_eq!(transposed.layout(), &transposed_layout);
        assert_eq!(logical(&transposed), vec![10, 20, 10, 20, 10, 20]);

        // NewAxis destination view: shape [1,2,3] with a rank-adding unit source.
        let mut base: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        {
            let mut view = base.i_mut((None, ..));
            assert_eq!(view.shape(), &[1, 2, 3]);
            let b = rt::tensor_from_nested!([[[[10, 20, 30], [40, 50, 60]]]], &device);
            view.assign_f(&b).unwrap();
        }
        assert_eq!(logical(&base), vec![10, 20, 30, 40, 50, 60]);

        // NewAxis destination view under ColMajor: trailing unit source axes.
        let device_col = dev(ColMajor);
        let mut base: Tensor<i32, _> = rt::zeros(([2, 3], &device_col));
        {
            let mut view = base.i_mut((None, ..));
            assert_eq!(view.shape(), &[1, 2, 3]);
            let b = rt::tensor_from_nested!([[[[10], [20], [30]], [[40], [50], [60]]]], &device_col);
            view.assign_f(&b).unwrap();
        }
        assert_eq!(logical(&base), vec![10, 20, 30, 40, 50, 60]);

        // Broadcast source views with rank-adding unit axes, passed directly.
        let base = rt::tensor_from_nested!([[10, 20, 30]], &device);
        let src = rt::broadcast_to(&base, vec![1, 1, 3]);
        assert_eq!(src.shape(), &[1, 1, 3]);
        let mut dst: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        dst.assign_f(&src).unwrap();
        assert_eq!(logical(&dst), vec![10, 20, 30, 10, 20, 30]);

        // Genuine repeated stride-0 source: [1,3] broadcast to [1,2,3] has
        // strides [0,0,1]; stripping the leading unit leaves a [2,3] stride-0 row source.
        let src = rt::broadcast_to(&base, vec![1, 2, 3]);
        assert_eq!(src.shape(), &[1, 2, 3]);
        assert_eq!(src.stride(), &[0, 0, 1]);
        let mut dst: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        dst.assign_f(&src).unwrap();
        assert_eq!(logical(&dst), vec![10, 20, 30, 10, 20, 30]);

        let base = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device_col);
        let src = rt::broadcast_to(&base, vec![2, 3, 1]);
        assert_eq!(src.shape(), &[2, 3, 1]);
        let mut dst: Tensor<i32, _> = rt::zeros(([2, 3], &device_col));
        dst.assign_f(&src).unwrap();
        assert_eq!(logical(&dst), vec![10, 20, 30, 40, 50, 60]);

        // Genuine repeated stride-0 source under ColMajor: [2,1] broadcast to
        // [2,3,1] repeats columns (stride 0 on axis 1) and has a trailing unit axis.
        let base = rt::tensor_from_nested!([[10], [20]], &device_col);
        let src = rt::broadcast_to(&base, vec![2, 3, 1]);
        assert_eq!(src.shape(), &[2, 3, 1]);
        assert_eq!(src.stride(), &[1, 0, 0]);
        let mut dst: Tensor<i32, _> = rt::zeros(([2, 3], &device_col));
        dst.assign_f(&src).unwrap();
        assert_eq!(logical(&dst), vec![10, 10, 10, 20, 20, 20]);

        // Rejected destination view leaves the parent untouched.
        let device = dev(RowMajor);
        let mut base = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let before = logical(&base);
        {
            let mut view = base.i_mut((.., slice!(0, 1)));
            let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
            let err = view.assign_f(&b).unwrap_err();
            assert!(is_layout_error(&err));
            assert!(format!("{err}").contains("cannot assign source shape"));
        }
        assert_eq!(logical(&base), before);

        // Dtype cast with frontier normalization: i32 [1,2,1] into f64 [2,3].
        let mut a: Tensor<f64, _> = rt::zeros(([2, 3], &device));
        let b = rt::tensor_from_nested!([[[10], [20]]], &device);
        a.assign_f(&b).unwrap();
        assert_eq!(logical(&a), vec![10.0, 10.0, 10.0, 20.0, 20.0, 20.0]);
    }

    #[test]
    fn test_broadcasted_destination_gate() {
        crate::specify_test!("test_broadcasted_destination_gate");
        let device = dev(RowMajor);

        // A raw stride-0 destination still triggers the conservative broadcasted
        // destination gate before any value normalization or device call.
        let (storage, _) = rt::arange((3.0, &device)).into_raw_parts();
        let mut c = Tensor::new(storage, Layout::new([2, 3], [0, 1], 0).unwrap());
        let before_layout = c.layout().clone();
        let before_len = c.raw().len();
        let b = rt::arange((6.0, &device)).into_shape([2, 3]);
        let err = c.assign_f(&b).unwrap_err();
        assert!(is_layout_error(&err));
        assert!(format!("{err}").contains("cannot assign to broadcasted tensor"));
        assert_eq!(c.layout(), &before_layout);
        assert_eq!(c.raw().len(), before_len);

        // The broadcasted-destination gate takes precedence over source
        // normalization and broadcast validation.
        let incompatible = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
        let err = c.assign_f(&incompatible).unwrap_err();
        assert!(is_layout_error(&err));
        assert!(format!("{err}").contains("cannot assign to broadcasted tensor"));
        assert_eq!(c.layout(), &before_layout);
        assert_eq!(c.raw().len(), before_len);

        let err = c.fill_f(1.0).unwrap_err();
        assert!(is_layout_error(&err));
    }
}
