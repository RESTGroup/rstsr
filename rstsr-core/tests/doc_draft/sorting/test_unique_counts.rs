#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_unique_counts {
    use super::*;
    use num::Complex;
    static FUNC: &str = "doc_unique_counts";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // # Examples: values and their multiplicities
        let a = rt::tensor_from_nested!([3, 1, 3, 2, 1], &device);
        let res = rt::unique_counts(&a);
        println!("{}", res.values);
        // [ 1 2 3]
        println!("{}", res.counts);
        // [ 2 1 2]
        assert_eq!(format!("{}", res.values), "[ 1 2 3]");
        assert_eq!(format!("{}", res.counts), "[ 2 1 2]");

        // # Examples: the result struct converts into a plain tuple
        let (values, counts) = res.into();
        println!("{}", values);
        // [ 1 2 3]
        println!("{}", counts);
        // [ 2 1 2]
        assert_eq!(format!("{}", values), "[ 1 2 3]");
        assert_eq!(format!("{}", counts), "[ 2 1 2]");
    }

    #[test]
    fn test_doc_orders() {
        crate::specify_test!("test_doc_orders");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // # Examples: first-occurrence order for a complex dtype follows the default order
        let c = |v: f64| Complex::new(v, 0.0);
        let a = rt::asarray((vec![c(0.), c(1.), c(0.), c(2.), c(0.), c(2.)], &device)).into_shape([2, 3]);
        let res = rt::unique_counts(&a);
        println!("{}", res.values);
        // [ 0+0i 1+0i 2+0i]
        println!("{}", res.counts);
        // [ 3 1 2]
        assert_eq!(format!("{}", res.values), "[ 0+0i 1+0i 2+0i]");
        assert_eq!(format!("{}", res.counts), "[ 3 1 2]");

        // # Elaborated examples: the same logical matrix under column-major default order
        device.set_default_order(ColMajor);
        let a = rt::asarray((vec![c(0.), c(2.), c(1.), c(0.), c(0.), c(2.)], &device)).into_shape([2, 3]);
        let res = rt::unique_counts(&a);
        println!("{}", res.values);
        // [ 0+0i 2+0i 1+0i]
        println!("{}", res.counts);
        // [ 3 2 1]
        assert_eq!(format!("{}", res.values), "[ 0+0i 2+0i 1+0i]");
        assert_eq!(format!("{}", res.counts), "[ 3 2 1]");
    }
}
