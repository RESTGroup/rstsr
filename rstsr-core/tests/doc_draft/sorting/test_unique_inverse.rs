#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_unique_inverse {
    use super::*;
    use num::Complex;
    static FUNC: &str = "doc_unique_inverse";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // # Examples: inverse mapping back to the unique entries
        let a = rt::tensor_from_nested!([3, 1, 3], &device);
        let res = rt::unique_inverse(&a);
        println!("{}", res.values);
        // [ 1 3]
        println!("{}", res.inverse_indices);
        // [ 1 0 1]
        assert_eq!(format!("{}", res.values), "[ 1 3]");
        assert_eq!(format!("{}", res.inverse_indices), "[ 1 0 1]");

        // # Examples: the result struct converts into a plain tuple
        let (values, inverse_indices) = res.into();
        assert_eq!(format!("{}", values), "[ 1 3]");
        assert_eq!(format!("{}", inverse_indices), "[ 1 0 1]");
    }

    #[test]
    fn test_doc_orders() {
        crate::specify_test!("test_doc_orders");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // # Examples: inverse slots for a complex dtype follow the default order
        let c = |v: f64| Complex::new(v, 0.0);
        let a = rt::asarray((vec![c(0.), c(1.), c(0.), c(2.), c(0.), c(2.)], &device)).into_shape([2, 3]);
        let res = rt::unique_inverse(&a);
        println!("{}", res.values);
        // [ 0+0i 1+0i 2+0i]
        println!("{}", res.inverse_indices);
        // [[ 0 1 0]
        //  [ 2 0 2]]
        assert_eq!(format!("{}", res.values), "[ 0+0i 1+0i 2+0i]");
        assert_eq!(format!("{}", res.inverse_indices), "[[ 0 1 0]\n [ 2 0 2]]");

        // # Elaborated examples: the same logical matrix under column-major default order
        device.set_default_order(ColMajor);
        let a = rt::asarray((vec![c(0.), c(2.), c(1.), c(0.), c(0.), c(2.)], &device)).into_shape([2, 3]);
        let res = rt::unique_inverse(&a);
        println!("{}", res.values);
        // [ 0+0i 2+0i 1+0i]
        println!("{}", res.inverse_indices);
        // [[ 0 2 0]
        //  [ 1 0 1]]
        assert_eq!(format!("{}", res.values), "[ 0+0i 2+0i 1+0i]");
        assert_eq!(format!("{}", res.inverse_indices), "[[ 0 2 0]\n [ 1 0 1]]");
    }
}
