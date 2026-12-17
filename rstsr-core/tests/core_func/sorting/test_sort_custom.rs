#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod custom_sort_custom {
    use super::*;
    use core::cmp::Ordering;
    use num::Complex;
    static FUNC: &str = "custom_sort_custom";

    #[test]
    fn test_complex_by_norm() {
        // documented escape hatch: complex sorted by squared magnitude
        crate::specify_test!("test_complex_by_norm");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a =
            rt::asarray((vec![Complex::new(3.0_f64, 0.0), Complex::new(1.0, 1.0), Complex::new(0.0, 2.0)], &device));
        let by_norm = |x: &Complex<f64>, y: &Complex<f64>| {
            let n1 = x.re * x.re + x.im * x.im;
            let n2 = y.re * y.re + y.im * y.im;
            n1.partial_cmp(&n2).unwrap_or(Ordering::Equal)
        };
        let out = a.sort_custom(-1, by_norm);
        let v = out.to_vec();
        // |1+1i|^2 = 2 < |2i|^2 = 4 < |3|^2 = 9
        assert_eq!(v[0], Complex::new(1.0, 1.0));
        assert_eq!(v[1], Complex::new(0.0, 2.0));
        assert_eq!(v[2], Complex::new(3.0, 0.0));
    }

    #[test]
    fn test_argsort_custom_matches_sort_custom() {
        crate::specify_test!("test_argsort_custom_matches_sort_custom");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // sort by residue mod 4; the rows are scrambled so the comparator (not
        // the input order) determines the result, and argsort's permutation must
        // reproduce the sorted values when applied through basic indexing.
        let raw = vec![3_i32, 1, 2, 0, 7, 5, 4, 6, 11, 9, 8, 10];
        let a = rt::asarray((raw, [3, 4], &device));
        let by_mod4 = |x: &i32, y: &i32| (x % 4).cmp(&(y % 4));
        let sorted = a.sort_custom(1, by_mod4);
        let idx = a.argsort_custom(1, by_mod4);
        for i in 0..3 {
            let row: Vec<i32> = (0..4).map(|j| sorted.i((i, j)).to_scalar()).collect();
            assert_eq!(row.iter().map(|x| x % 4).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
            for j in 0..4 {
                let vi = sorted.i((i, j)).to_scalar();
                let orig = a.i((i, idx.i((i, j)).to_scalar())).to_scalar();
                assert_eq!(vi, orig);
            }
        }
    }
}

#[cfg(test)]
mod custom_sort_args_forms {
    use super::*;
    static FUNC: &str = "custom_sort_args_forms";

    #[test]
    fn test_sort_custom_args_forms() {
        // host-closure comparators share the argument overloads (CPU/Faer only:
        // CUDA/HIP do not implement `OpSortCustomAPI`).
        crate::specify_test!("test_sort_custom_args_forms");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([3, 1, 2], &device);
        let descending = vec![3, 2, 1];
        let descending_idx = vec![0, 2, 1];
        let cmp = |x: &i32, y: &i32| y.cmp(x);
        assert_eq!(a.sort_custom((0, false), cmp).to_vec(), descending);
        assert_eq!(a.sort_custom(None, cmp).to_vec(), descending);
        assert_eq!(a.argsort_custom((0, false), cmp).to_vec(), descending_idx);
        assert_eq!(a.argsort_custom(None, cmp).to_vec(), descending_idx);
    }
}
