use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_tensordot {
    use super::*;
    static FUNC: &str = "doc_tensordot";

    #[test]
    fn test_tensordot() {
        crate::specify_test!("test_tensordot");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // matrix product (axes = 1)
        let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);
        let c = rt::tensordot(&a, &b, 1);
        assert_eq!(c.shape(), &[2, 2]);
        println!("{c}");
        // [[ 19 22]
        //  [ 43 50]]
        let expected = rt::tensor_from_nested!([[19, 22], [43, 50]], &device);
        assert!(rt::allclose(&c, &expected, None));
        assert_eq!(format!("{c}"), "[[ 19 22]\n [ 43 50]]");

        // outer product (axes = 0)
        let a = rt::tensor_from_nested!([1, 2], &device);
        let b = rt::tensor_from_nested!([3, 4], &device);
        let c = rt::tensordot(&a, &b, 0);
        println!("{c}");
        // [[ 3 4]
        //  [ 6 8]]
        let expected = rt::tensor_from_nested!([[3, 4], [6, 8]], &device);
        assert!(rt::allclose(&c, &expected, None));
        assert_eq!(format!("{c}"), "[[ 3 4]\n [ 6 8]]");
    }
}

// # Overload List snippet: one call per distinct axes behavior
#[cfg(test)]
mod doc_tensordot_overload {
    use super::*;
    static FUNC: &str = "doc_tensordot_overload";

    #[test]
    fn test_tensordot() {
        crate::specify_test!("test_tensordot");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);

        // integer n = 1: the matrix product
        println!("{}", rt::tensordot(&a, &b, 1));
        // [[ 19 22]
        //  [ 43 50]]
        assert_eq!(format!("{}", rt::tensordot(&a, &b, 1)), "[[ 19 22]\n [ 43 50]]");

        // None or (): the default n = 2 (full contraction)
        println!("{}", rt::tensordot(&a, &b, None));
        // 70
        assert_eq!(format!("{}", rt::tensordot(&a, &b, None)), "70");

        // () is accepted as the same default n = 2 (full contraction)
        println!("{}", rt::tensordot(&a, &b, ()));
        // 70
        assert_eq!(format!("{}", rt::tensordot(&a, &b, ())), "70");

        // (axes_a, axes_b): contract different axes of each operand
        println!("{}", rt::tensordot(&a, &b, ([1, 0], [0, 1])));
        // 69
        assert_eq!(format!("{}", rt::tensordot(&a, &b, ([1, 0], [0, 1]))), "69");

        // a pair of integers: contract a's axis 1 with b's axis 0 (the matrix product here)
        println!("{}", rt::tensordot(&a, &b, (1, 0)));
        // [[ 19 22]
        //  [ 43 50]]
        assert_eq!(format!("{}", rt::tensordot(&a, &b, (1, 0))), "[[ 19 22]\n [ 43 50]]");

        // bare collection: shorthand for the same axes in both operands
        println!("{}", rt::tensordot(&a, &b, [0, 1]));
        // 70
        assert_eq!(format!("{}", rt::tensordot(&a, &b, [0, 1])), "70");
    }
}
