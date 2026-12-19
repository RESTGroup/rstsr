#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_unique_all {
    use super::*;
    static FUNC: &str = "doc_unique_all";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // # Examples: all four fields in one pass
        let a = rt::tensor_from_nested!([3, 1, 3], &device);
        let res = rt::unique_all(&a);
        println!("{}", res.values);
        // [ 1 3]
        println!("{}", res.indices);
        // [ 1 0]
        println!("{}", res.inverse_indices);
        // [ 1 0 1]
        println!("{}", res.counts);
        // [ 1 2]
        assert_eq!(format!("{}", res.values), "[ 1 3]");
        assert_eq!(format!("{}", res.indices), "[ 1 0]");
        assert_eq!(format!("{}", res.inverse_indices), "[ 1 0 1]");
        assert_eq!(format!("{}", res.counts), "[ 1 2]");

        // # Examples: the result struct converts into a plain 4-tuple
        let (values, indices, inverse_indices, counts) = res.into();
        assert_eq!(format!("{}", values), "[ 1 3]");
        assert_eq!(format!("{}", indices), "[ 1 0]");
        assert_eq!(format!("{}", inverse_indices), "[ 1 0 1]");
        assert_eq!(format!("{}", counts), "[ 1 2]");
    }

    #[test]
    fn test_doc_orders() {
        crate::specify_test!("test_doc_orders");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // # Examples: first-occurrence indices follow the default order while values stay ascending
        let a = rt::tensor_from_nested!([[1, 2], [3, 1]], &device);
        let res = rt::unique_all(&a);
        println!("{}", res.values);
        // [ 1 2 3]
        println!("{}", res.indices);
        // [ 0 1 2]
        // Debug form includes the layout and the device default order
        let dbg = format!("{:?}", res.indices);
        println!("{dbg}");
        println!("{}", res.inverse_indices);
        // [[ 0 1]
        //  [ 2 0]]
        println!("{}", res.counts);
        // [ 2 1 1]
        assert_eq!(format!("{}", res.values), "[ 1 2 3]");
        assert_eq!(format!("{}", res.indices), "[ 0 1 2]");
        assert_eq!(
            dbg,
            format!(
                "\n=== Debug Tensor Print ===\n[ 0 1 2]\n{:?}\n1-Dim (dyn), contiguous: CcFf\nshape: [3], stride: [1], offset: 0\nType: {}\n==========================\n",
                device,
                core::any::type_name_of_val(&res.indices),
            )
        );
        assert_eq!(format!("{}", res.inverse_indices), "[[ 0 1]\n [ 2 0]]");
        assert_eq!(format!("{}", res.counts), "[ 2 1 1]");

        // # Elaborated examples: the same logical matrix under column-major default order
        device.set_default_order(ColMajor);
        let a = rt::tensor_from_nested!([[1, 2], [3, 1]], &device);
        let res = rt::unique_all(&a);
        println!("{}", res.values);
        // [ 1 2 3]
        println!("{}", res.indices);
        // [ 0 2 1]
        // Debug form includes the layout and the device default order
        let dbg = format!("{:?}", res.indices);
        println!("{dbg}");
        println!("{}", res.inverse_indices);
        // [[ 0 1]
        //  [ 2 0]]
        println!("{}", res.counts);
        // [ 2 1 1]
        assert_eq!(format!("{}", res.values), "[ 1 2 3]");
        assert_eq!(format!("{}", res.indices), "[ 0 2 1]");
        assert_eq!(
            dbg,
            format!(
                "\n=== Debug Tensor Print ===\n[ 0 2 1]\n{:?}\n1-Dim (dyn), contiguous: CcFf\nshape: [3], stride: [1], offset: 0\nType: {}\n==========================\n",
                device,
                core::any::type_name_of_val(&res.indices),
            )
        );
        assert_eq!(format!("{}", res.inverse_indices), "[[ 0 1]\n [ 2 0]]");
        assert_eq!(format!("{}", res.counts), "[ 2 1 1]");
    }
}
