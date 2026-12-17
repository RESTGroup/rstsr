//! Sort-dependent `take_along_axis` tests: CPU/Faer-only.
//!
//! `argsort`/`sort` are not available on the CUDA/HIP rows, so these two
//! NumPy-transferred tests live outside `test_take_along_axis.rs`.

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

        let a = (rt::arange((60, &device)) * 7).mapv(|x| x % 13).into_shape([3, 4, 5]);
        for axis in 0..a.ndim() {
            let idx = a.argsort(axis as isize).mapv(|v| v as isize);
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

        let a = (rt::arange((20, &device)) * 7).mapv(|x| x % 11).into_shape([4, 5]);
        let idx = a.argsort(1).mapv(|v| v as isize);
        let gathered = a.take_along_axis(&idx, 1);
        let sorted = a.sort(1);
        assert_equal(gathered, &sorted, None);
    }
}
