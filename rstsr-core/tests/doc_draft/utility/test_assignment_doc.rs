//! Doc-draft twins of the assignment docstrings.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_assign_fill {
    use super::*;
    static FUNC: &str = "doc_assign_fill";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // assign casts the dtype as needed
        let mut a: Tensor<f32, _> = rt::zeros(([2, 3], &device));
        let b = rt::arange((6, &device)).into_shape([2, 3]);
        a.assign(&b);
        println!("{a}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        assert_eq!(format!("{a}"), "[[ 0 1 2]\n [ 3 4 5]]");

        // broadcastable sources are assigned element-wise
        let mut c: Tensor<f32, _> = rt::zeros(([2, 3], &device));
        let row = rt::tensor_from_nested!([[1.0, 2.0, 3.0]], &device);
        c.assign(row.view().into_shape([1, 3]));
        println!("{c}");
        // [[ 1 2 3]
        //  [ 1 2 3]]
        assert_eq!(format!("{c}"), "[[ 1 2 3]\n [ 1 2 3]]");

        // fill sets every element
        let mut d: Tensor<i32, _> = rt::zeros(([2, 2], &device));
        d.fill(7);
        println!("{d}");
        // [[ 7 7]
        //  [ 7 7]]
        assert_eq!(format!("{d}"), "[[ 7 7]\n [ 7 7]]");

        // destination-bound: rank-adding leading unit axes are stripped under RowMajor
        let mut e: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let unit = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
        e.assign(&unit);
        println!("{e}");
        // [[ 10 20 30]
        //  [ 40 50 60]]
        assert_eq!(format!("{e}"), "[[ 10 20 30]\n [ 40 50 60]]");

        // a broadcast that would enlarge the destination is rejected without writing
        let mut f: Tensor<i32, _> = rt::zeros(([2, 1], &device));
        let bad = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
        let err = f.assign_f(&bad).unwrap_err();
        assert!(format!("{err}").contains("cannot assign source shape"));
        assert_eq!(format!("{f}"), "[[ 0]\n [ 0]]");

        // ColMajor mirrors the frontier: trailing unit axes are stripped, and a
        // lower-rank source aligns from the first axis
        device.set_default_order(ColMajor);
        let mut g: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let unit_col = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
        g.assign(&unit_col);
        println!("{g}");
        // [[ 10 20 30]
        //  [ 40 50 60]]
        assert_eq!(format!("{g}"), "[[ 10 20 30]\n [ 40 50 60]]");

        let mut h: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let col = rt::tensor_from_nested!([10, 20], &device);
        h.assign(&col);
        println!("{h}");
        // [[ 10 10 10]
        //  [ 20 20 20]]
        assert_eq!(format!("{h}"), "[[ 10 10 10]\n [ 20 20 20]]");
    }
}
