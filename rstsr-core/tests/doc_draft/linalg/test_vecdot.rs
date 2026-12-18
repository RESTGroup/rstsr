use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_vecdot {
    use super::*;
    static FUNC: &str = "doc_vecdot";

    #[test]
    fn test_vecdot() {
        crate::specify_test!("test_vecdot");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // Basic vector dot product
        let a = rt::tensor_from_nested!([1, 2, 3], &device);
        let b = rt::tensor_from_nested!([4, 5, 6], &device);
        let result = rt::vecdot(&a, &b, None);
        println!("{result}");
        // 32
        assert_eq!(format!("{result}"), "32");
        assert_eq!(result.to_scalar(), 32);

        // 2-dim dot product
        let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);
        let result = rt::vecdot(&a, &b, None);
        println!("{result}");
        // [ 17 53]
        assert_eq!(format!("{result}"), "[ 17 53]");
        let expected = rt::tensor_from_nested!([17, 53], &device);
        assert!(rt::allclose(&result, &expected, None));

        // 2-dim broadcasted dot product (row-major)
        let a = rt::tensor_from_nested!([[0., 5., 0.], [0., 0., 10.], [0., 6., 8.]], &device);
        let b = rt::tensor_from_nested!([0., 0.6, 0.8], &device);
        let result = rt::vecdot(&a, &b, None);
        println!("{result}");
        // [ 3 8 10]
        assert_eq!(format!("{result}"), "[ 3 8 10]");
        let expected = rt::tensor_from_nested!([3., 8., 10.], &device);
        assert!(rt::allclose(&result, &expected, None));

        // complex dot product (conjugates a)
        use num::complex::c64;
        let a = rt::tensor_from_nested!([c64(1., 0.), c64(2., 2.), c64(3., 0.)], &device);
        let b = rt::tensor_from_nested!([c64(1., 0.), c64(2., 0.), c64(3., 3.)], &device);
        // 1 * 1 + (2 - 2j) * 2 + 3 * (3 + 3j) = 14 + 5j
        //          conj               identity
        let result = rt::vecdot(&a, &b, None);
        println!("{result}");
        // 14+5i
        assert_eq!(format!("{result}"), "14+5i");
        assert_eq!(result.to_scalar(), c64(14., 5.));

        // same axes in both inputs ([0, 1] is shorthand for ([0, 1], [0, 1]))
        let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);
        let result = rt::vecdot(&a, &b, [0, 1]);
        assert!(rt::allclose(&result, rt::vecdot(&a, &b, ([0, 1], [0, 1])), None));
        println!("{result}");
        // 70
        assert_eq!(format!("{result}"), "70");
        assert_eq!(result.to_scalar(), 70);
    }

    #[test]
    fn test_doc_rank_differing_order() {
        crate::specify_test!("test_doc_rank_differing_order");

        // RowMajor: the free axes of the operands have different ranks ([3] and [2, 3]),
        // so broadcasting aligns them from the trailing axis
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        let a = rt::arange((12, &device)).into_shape([3, 4]);
        let b = rt::arange((24, &device)).into_shape([2, 3, 4]);
        let result = rt::vecdot(&a, &b, (1, 2));
        println!("{:?}", result.shape());
        println!("{result}");
        assert_eq!(format!("{:?}", result.shape()), "[2, 3]");
        assert_eq!(format!("{result}"), "[[ 14 126 366]\n [ 86 390 822]]");

        // ColMajor: free axes align from the leading axis, so the free shapes [3] and
        // [2, 3] cannot be broadcast together
        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);
        let a_col = rt::arange((12, &col_device)).into_shape([3, 4]);
        let b_col = rt::arange((24, &col_device)).into_shape([2, 3, 4]);
        let r = rt::vecdot_f(&a_col, &b_col, (1, 2));
        println!("{}", r.is_err());
        assert!(r.is_err());
        println!("{:?}", r.as_ref().unwrap_err().inner);

        // the broadcast example whose free axes are [3] and [] is order-independent
        let a = rt::tensor_from_nested!([[0., 5., 0.], [0., 0., 10.], [0., 6., 8.]], &col_device);
        let b = rt::tensor_from_nested!([0., 0.6, 0.8], &col_device);
        let result = rt::vecdot(&a, &b, None);
        println!("{result}");
        assert_eq!(format!("{result}"), "[ 3 8 10]");
    }
}

// # Overload List snippet: one call per distinct axes_pair behavior
#[cfg(test)]
mod doc_vecdot_overload {
    use super::*;
    static FUNC: &str = "doc_vecdot_overload";

    #[test]
    fn test_vecdot() {
        crate::specify_test!("test_vecdot");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
        let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);

        // None (or ()): the default, contracting the last axis
        println!("{}", rt::vecdot(&a, &b, None));
        // [ 17 53]
        assert_eq!(format!("{}", rt::vecdot(&a, &b, None)), "[ 17 53]");

        // integer: contract that axis in both operands
        println!("{}", rt::vecdot(&a, &b, 0));
        // [ 26 44]
        assert_eq!(format!("{}", rt::vecdot(&a, &b, 0)), "[ 26 44]");

        // (axes_a, axes_b): contract different axes of each operand
        println!("{}", rt::vecdot(&a, &b, ([0, 1], [0, 1])));
        // 70
        assert_eq!(format!("{}", rt::vecdot(&a, &b, ([0, 1], [0, 1]))), "70");

        // bare collection: shorthand for the same axes in both operands
        println!("{}", rt::vecdot(&a, &b, [0, 1]));
        // 70
        assert_eq!(format!("{}", rt::vecdot(&a, &b, [0, 1])), "70");
    }
}
