//! Sort-dependent `take_along_axis` tests.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod numpy_take_along_axis {
    use super::*;
    static FUNC: &str = "numpy_take_along_axis";

    #[test]
    fn test_argequivalent() {
        // numpy: v2.5.2 | lib/tests/test_shape_base.py::TestTakeAlongAxis::test_argequivalent (L41)
        // take_along_axis(a, argsort(a, axis), axis) == sort(a, axis) for every axis.
        crate::specify_test!("test_argequivalent");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let data: Vec<i32> = (0..60).map(|x| (x * 7) % 13).collect();
        let a = rt::asarray((data, &device)).into_shape([3, 4, 5]);
        for axis in 0..a.ndim() {
            // No direct usize -> isize cast; go through i64.
            let order = a.argsort(axis as isize);
            let order_i64 = order.astype::<i64>();
            let idx = order_i64.astype::<isize>();
            let gathered = a.take_along_axis(&idx, axis as isize);
            assert_equal(gathered, rt::sort(&a, axis as isize), None);
        }
    }
}

#[cfg(test)]
mod custom_take_along_axis {
    use super::*;
    static FUNC: &str = "custom_take_along_axis";

    #[test]
    fn test_argsort_roundtrip() {
        // take_along_axis(a, argsort(a, axis), axis) == sort(a, axis)
        crate::specify_test!("test_argsort_roundtrip");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let data: Vec<i32> = (0..20).map(|x| (x * 7) % 11).collect();
        let a = rt::asarray((data, &device)).into_shape([4, 5]);
        // No direct usize -> isize cast; go through i64.
        let order = a.argsort(1);
        let order_i64 = order.astype::<i64>();
        let idx = order_i64.astype::<isize>();
        let gathered = a.take_along_axis(&idx, 1);
        let sorted = a.sort(1);
        assert_equal(gathered, &sorted, None);
    }
}
