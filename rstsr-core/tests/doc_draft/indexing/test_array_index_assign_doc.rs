//! doc_draft for `array_index_assign` (array-indexing assignment / setter).

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_array_index_assign {
    use super::*;
    static FUNC: &str = "doc_array_index_assign";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // a host list indexes the first axis; the value is the two matching rows
        let mut a = rt::arange((12, &device)).into_shape([3, 4]);
        let rows = rt::tensor_from_nested!([[100, 101, 102, 103], [-1, -2, -3, -4]], &device);
        a.array_index_assign([2, 0], &rows);
        println!("{a}");
        // [[ -1 -2 -3 -4]
        //  [ 4 5 6 7]
        //  [ 100 101 102 103]]
        assert_eq!(format!("{a}"), "[[ -1 -2 -3 -4]\n [ 4 5 6 7]\n [ 100 101 102 103]]");
        assert_eq!(a.into_shape([-1]).to_vec(), vec![-1, -2, -3, -4, 4, 5, 6, 7, 100, 101, 102, 103]);

        // a boolean mask selects the rows it keeps (the value is cast to f64)
        let mut a: Tensor<f64, _> = rt::zeros(([3, 2], &device));
        let mask = rt::asarray((vec![true, false, true], &device));
        a.array_index_assign(&mask, rt::full(([2, 2], 1.5f64, &device)));
        println!("{a}");
        // [[ 1.5 1.5]
        //  [ 0 0]
        //  [ 1.5 1.5]]
        assert_eq!(format!("{a}"), "[[ 1.5 1.5]\n [ 0 0]\n [ 1.5 1.5]]");
        assert_eq!(a.into_shape([-1]).to_vec(), vec![1.5, 1.5, 0.0, 0.0, 1.5, 1.5]);

        // duplicate index targets: the value written last wins
        let mut e: Tensor<i64, _> = rt::zeros(([4], &device));
        e.array_index_assign([3, 3, 3], rt::tensor_from_nested!([1i64, 2, 3], &device));
        assert_eq!(e.to_vec(), vec![0, 0, 0, 3]);

        // # Overload List snippet: one call per distinct behavior / accepted kind.
        // (1) a single per-axis indexer + tensor value
        let mut a = rt::arange((12, &device)).into_shape([3, 4]);
        let rows = rt::tensor_from_nested!([[100, 101, 102, 103], [-1, -2, -3, -4]], &device);
        a.array_index_assign([2, 0], &rows);
        println!("{a}");
        // [[ -1 -2 -3 -4]
        //  [ 4 5 6 7]
        //  [ 100 101 102 103]]
        assert_eq!(format!("{a}"), "[[ -1 -2 -3 -4]\n [ 4 5 6 7]\n [ 100 101 102 103]]");

        // (2) a tuple of per-axis indexers + an owned tensor value
        let mut b: Tensor<i32, _> = rt::zeros(([3, 4], &device));
        b.array_index_assign(([0, 2], [1, 3]), rt::tensor_from_nested!([7, 8], &device));
        println!("{b}");
        // [[ 0 7 0 0]
        //  [ 0 0 0 0]
        //  [ 0 0 0 8]]
        assert_eq!(format!("{b}"), "[[ 0 7 0 0]\n [ 0 0 0 0]\n [ 0 0 0 8]]");

        // (3) an explicit `Vec<ArrayIndexer<B>>` list
        let mut c: Tensor<i32, _> = rt::zeros(([3, 4], &device));
        let indexers: Vec<ArrayIndexer<DeviceType>> = vec![ArrayIndexer::from([0, 2]), ArrayIndexer::from([1, 3])];
        c.array_index_assign(indexers, rt::tensor_from_nested!([7, 8], &device));
        println!("{c}");
        // [[ 0 7 0 0]
        //  [ 0 0 0 0]
        //  [ 0 0 0 8]]
        assert_eq!(format!("{c}"), "[[ 0 7 0 0]\n [ 0 0 0 0]\n [ 0 0 0 8]]");

        // (4) an `AxesIndex<ArrayIndexer<B>>` (`Val` = one indexer)
        let mut d: Tensor<i32, _> = rt::zeros(([3, 4], &device));
        let vals = rt::tensor_from_nested!([[9, 9, 9, 9], [5, 5, 5, 5]], &device);
        d.array_index_assign(AxesIndex::Val(ArrayIndexer::from([0, 2])), &vals);
        println!("{d}");
        // [[ 9 9 9 9]
        //  [ 0 0 0 0]
        //  [ 5 5 5 5]]
        assert_eq!(format!("{d}"), "[[ 9 9 9 9]\n [ 0 0 0 0]\n [ 5 5 5 5]]");

        // 2-D broadcast selection with duplicate destinations: visit order decides
        device.set_default_order(RowMajor);
        let rows = rt::tensor_from_nested!([[0, 0], [0, 0]], &device);
        let cols = rt::tensor_from_nested!([[0, 1], [1, 0]], &device);
        let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let mut a: Tensor<i32, _> = rt::zeros(([1, 2], &device));
        a.array_index_assign((rows, cols), &vals);
        println!("{a}");
        // [[ 4 3]]
        assert_eq!(format!("{a}"), "[[ 4 3]]");

        device.set_default_order(ColMajor);
        let rows = rt::tensor_from_nested!([[0, 0], [0, 0]], &device);
        let cols = rt::tensor_from_nested!([[0, 1], [1, 0]], &device);
        let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let mut b: Tensor<i32, _> = rt::zeros(([1, 2], &device));
        b.array_index_assign((rows, cols), &vals);
        println!("{b}");
        // [[ 4 2]]
        assert_eq!(format!("{b}"), "[[ 4 2]]");

        // a basic selection (.., 0:1) is a destination-bound slice assignment:
        // RowMajor strips the leading unit axis of [1,2,1]
        device.set_default_order(RowMajor);
        let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let v = rt::tensor_from_nested!([[[10], [20]]], &device);
        a.array_index_assign((.., slice!(0, 1)), &v);
        println!("{a}");
        // [[ 10 1 2]
        //  [ 20 4 5]]
        assert_eq!(format!("{a}"), "[[ 10 1 2]\n [ 20 4 5]]");

        // ColMajor mirrors the frontier and strips the trailing unit axis of [2,1,1]
        device.set_default_order(ColMajor);
        let mut b = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let v = rt::tensor_from_nested!([[[10]], [[20]]], &device);
        b.array_index_assign((.., slice!(0, 1)), &v);
        println!("{b}");
        // [[ 10 1 2]
        //  [ 20 4 5]]
        assert_eq!(format!("{b}"), "[[ 10 1 2]\n [ 20 4 5]]");

        // a value that would enlarge the basic selection is rejected without writing
        let mut c = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let bad = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
        assert!(c.array_index_assign_f((.., slice!(0, 1)), &bad).is_err());
        assert_eq!(format!("{c}"), "[[ 0 1 2]\n [ 3 4 5]]");
    }
}
