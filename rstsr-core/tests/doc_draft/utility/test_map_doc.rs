//! Doc-draft twins of the map_elementwise docstrings.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_map {
    use super::*;
    static FUNC: &str = "doc_map";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);

        // map: element-wise function by reference
        let b = a.map(|x| x * 2);
        println!("{b}");
        // [[ 0 2 4]
        //  [ 6 8 10]]
        assert_eq!(format!("{b}"), "[[ 0 2 4]\n [ 6 8 10]]");

        // mapv: by value, arbitrary output dtype
        let c = a.mapv(|x| x as f64 / 2.0);
        println!("{c}");
        // [[ 0 0.5 1]
        //  [ 1.5 2 2.5]]
        assert_eq!(format!("{c}"), "[[ 0 0.5 1]\n [ 1.5 2 2.5]]");

        // mapi: in place by mutable reference
        let mut d = a.clone();
        d.mapi(|x| *x += 1);
        println!("{d}");
        // [[ 1 2 3]
        //  [ 4 5 6]]
        assert_eq!(format!("{d}"), "[[ 1 2 3]\n [ 4 5 6]]");

        // mapb: two tensors, broadcast against each other
        let e = rt::full(([2, 3], 10, &device));
        let f = a.mapb(&e, |x, y| x + y);
        println!("{f}");
        // [[ 10 11 12]
        //  [ 13 14 15]]
        assert_eq!(format!("{f}"), "[[ 10 11 12]\n [ 13 14 15]]");
    }

    #[test]
    fn test_doc_dtype() {
        crate::specify_test!("test_doc_dtype");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // map: the output dtype follows the closure return type
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let c = a.map(|x| *x as f64 / 2.0);
        println!("{c}");
        // [[ 0 0.5 1]
        //  [ 1.5 2 2.5]]
        assert_eq!(format!("{c}"), "[[ 0 0.5 1]\n [ 1.5 2 2.5]]");
    }
}

#[cfg(test)]
mod doc_mapb {
    use super::*;
    static FUNC: &str = "doc_mapb";

    #[test]
    fn test_doc_orders() {
        crate::specify_test!("test_doc_orders");
        let mut device = TESTCFG.device.clone();

        // RowMajor: shapes align from the last axis, so a [3] operand broadcasts
        // against the trailing axis of [2, 3].
        device.set_default_order(RowMajor);
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = rt::arange((3, &device));
        let c = a.mapb(&b, |x, y| x + y);
        println!("{c}");
        // [[ 0 2 4]
        //  [ 3 5 7]]
        assert_eq!(format!("{c}"), "[[ 0 2 4]\n [ 3 5 7]]");

        // ColMajor: shapes align from the first axis; the same [2, 3] vs [3] pair
        // is rejected because the leading axes 2 and 3 disagree.
        device.set_default_order(ColMajor);
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = rt::arange((3, &device));
        let r = a.mapb_f(&b, |x, y| x + y);
        println!("{}", r.is_err());
        // true
        assert!(r.is_err());
        assert_eq!(format!("{}", r.is_err()), "true");
        let err_msg = format!("{:?}", r.unwrap_err().inner);
        println!("{err_msg}");
        // InvalidLayout("rstsr-common/src/layout/broadcast.rs:70: Error::InvalidLayout :
        // Broadcasting failed. : d1 = 2 not equal to d2 = 3")
        assert!(err_msg.contains("Error::InvalidLayout"));
        assert!(err_msg.contains("Broadcasting failed."));
        assert!(err_msg.contains("d1 = 2 not equal to d2 = 3"));

        // RowMajor: [2, 3] with [1, 3] broadcasts on the trailing axis.
        device.set_default_order(RowMajor);
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = rt::arange((3, &device)).into_shape([1, 3]);
        let c = a.mapb(&b, |x, y| x + y);
        println!("{c}");
        // [[ 0 2 4]
        //  [ 3 5 7]]
        assert_eq!(format!("{c}"), "[[ 0 2 4]\n [ 3 5 7]]");

        // ColMajor: the same pair broadcasts on the leading axis instead.
        device.set_default_order(ColMajor);
        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let b = rt::arange((3, &device)).into_shape([1, 3]);
        let c = a.mapb(&b, |x, y| x + y);
        println!("{c}");
        // [[ 0 3 6]
        //  [ 1 4 7]]
        assert_eq!(format!("{c}"), "[[ 0 3 6]\n [ 1 4 7]]");
    }
}
