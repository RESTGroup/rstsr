use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_into_compatible_shape {
    use super::*;
    static FUNC: &str = "doc_into_compatible_shape";

    #[test]
    fn compatible_reshape() {
        crate::specify_test!("compatible_reshape");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // shape: (4, 6), stride: (6, 1), c-contiguous
        let a = rt::arange((24, &device)).into_shape([4, 6]);
        // Split a dimension: (4, 6) -> (2, 2, 6) - layout compatible
        let b = a.into_compatible_shape([2, 2, 6], RowMajor);
        assert_eq!(b.shape(), &[2, 2, 6]);
    }

    #[test]
    fn incompatible_reshape() {
        crate::specify_test!("incompatible_reshape");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // shape: (4, 6, 9), stride: (72, 9, 1), not c-contiguous
        let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
        // layout compatible
        assert!(a.to_compatible_shape_f([4, 6 * 9], RowMajor).is_ok());
        // layout incompatible
        assert!(a.to_compatible_shape_f([4 * 6, 9], RowMajor).is_err());
    }

    #[test]
    fn overload_list() {
        // # Overload List snippet: shape (integer vs list) and order (explicit vs None)
        crate::specify_test!("overload_list");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device));
        println!("{:?}", a.to_compatible_shape([2, 3], RowMajor).shape()); // list shape, explicit
                                                                           // order
                                                                           // [2, 3]
        assert_eq!(a.to_compatible_shape([2, 3], RowMajor).shape(), &[2, 3]);
        assert_eq!(format!("{:?}", a.to_compatible_shape([2, 3], RowMajor).shape()), "[2, 3]");

        println!("{:?}", a.to_compatible_shape(6, None).shape()); // integer shape, order = None
                                                                  // [6]
        assert_eq!(a.to_compatible_shape(6, None).shape(), &[6]);
        assert_eq!(format!("{:?}", a.to_compatible_shape(6, None).shape()), "[6]");
    }

    #[test]
    fn test_doc_col_major() {
        crate::specify_test!("test_doc_col_major");

        let mut col_device = TESTCFG.device.clone();
        col_device.set_default_order(ColMajor);

        // shape: (4, 6, 9), stride: (1, 4, 32), f-preferred but not compact
        let a = rt::arange((288, &col_device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));

        // Explicit ColMajor order: the first two dimensions are contiguous.
        // [4, 6 * 9] is layout-incompatible, [4 * 6, 9] is layout-compatible.
        println!("{}", a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_ok());
        // false
        assert!(!a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_ok());
        println!("{}", a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_err());
        // false
        assert!(!a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_err());

        // Explicit RowMajor order on the same ColMajor-device tensor:
        // neither merge is compatible.
        println!("{}", a.to_compatible_shape_f([4, 6 * 9], RowMajor).is_ok());
        // false
        assert!(!a.to_compatible_shape_f([4, 6 * 9], RowMajor).is_ok());
        println!("{}", a.to_compatible_shape_f([4 * 6, 9], RowMajor).is_err());
        // true
        assert!(a.to_compatible_shape_f([4 * 6, 9], RowMajor).is_err());

        // Complementary checks for the mirrored ColMajor example:
        // [4, 6 * 9] errors, [4 * 6, 9] succeeds under ColMajor order.
        println!("{}", a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_err());
        // true
        assert!(a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_err());
        println!("{}", a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_ok());
        // true
        assert!(a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_ok());
    }
}
