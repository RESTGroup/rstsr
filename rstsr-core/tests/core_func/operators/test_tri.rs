//! Custom (non-docstring) tests for the triangular pack/unpack functions:
//! the `uplo`/`symm` behavior that the docstring examples do not cover, the
//! free-function/method equivalence, and the `_with_output` forms.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::DeviceType;
use crate::TESTCFG;

#[cfg(test)]
mod custom_tri {
    use super::*;
    static FUNC: &str = "custom_tri";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);

        // both convenience forms: pack values and their symmetric restore
        let packed_l = a.pack_tril();
        assert_eq!(packed_l.to_vec(), vec![1.0, 4.0, 5.0, 7.0, 8.0, 9.0]);
        let packed_u = a.pack_triu();
        assert_eq!(packed_u.to_vec(), vec![1.0, 2.0, 3.0, 5.0, 6.0, 9.0]);
        assert_eq!(format!("{}", packed_l.unpack_tril(FlagSymm::Sy)), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");
        assert_eq!(format!("{}", packed_u.unpack_triu(FlagSymm::Sy)), "[[ 1 2 3]\n [ 2 5 6]\n [ 3 6 9]]");

        // the general forms agree with the lower/upper convenience forms
        assert_eq!(a.pack_tri(FlagUpLo::L).to_vec(), packed_l.to_vec());
        assert_eq!(a.pack_tri(FlagUpLo::U).to_vec(), packed_u.to_vec());
        assert_eq!(format!("{}", packed_l.unpack_tri(FlagUpLo::L, FlagSymm::Sy)), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");

        // the free functions agree with the associated methods
        assert_eq!(rt::pack_tri(&a, FlagUpLo::L).to_vec(), packed_l.to_vec());
        assert_eq!(rt::pack_tri(&a, FlagUpLo::U).to_vec(), packed_u.to_vec());
        assert_eq!(rt::pack_tril(&a).to_vec(), packed_l.to_vec());
        assert_eq!(rt::pack_triu(&a).to_vec(), packed_u.to_vec());
        assert_eq!(
            format!("{}", rt::unpack_tril(&packed_l, FlagSymm::Sy)),
            format!("{}", packed_l.unpack_tril(FlagSymm::Sy))
        );
        assert_eq!(
            format!("{}", rt::unpack_triu(&packed_u, FlagSymm::Sy)),
            format!("{}", packed_u.unpack_triu(FlagSymm::Sy))
        );

        let p = rt::tensor_from_nested!([1.0, 4.0, 5.0, 7.0, 8.0, 9.0], &device);

        // `symm` derives the opposite triangle: `Ay` negates and zeroes the diagonal
        assert_eq!(format!("{}", p.unpack_tri(FlagUpLo::L, FlagSymm::Ay)), "[[ 0 -4 -7]\n [ 4 0 -8]\n [ 7 8 0]]");

        // `N` assumes no symmetry and zero-fills the opposite triangle, for both `uplo`
        assert_eq!(format!("{}", p.unpack_tri(FlagUpLo::L, FlagSymm::N)), "[[ 1 0 0]\n [ 4 5 0]\n [ 7 8 9]]");
        assert_eq!(format!("{}", p.unpack_tri(FlagUpLo::U, FlagSymm::N)), "[[ 1 4 5]\n [ 0 7 8]\n [ 0 0 9]]");

        // a strided packed vector takes the non-contiguous inner path; `N` still zero-fills
        let base = rt::linspace((0.0, 11.0, 12, &device));
        let strided = base.i(slice!(0, 12, 2));
        assert_eq!(format!("{}", strided.unpack_tri(FlagUpLo::L, FlagSymm::N)), "[[ 0 0 0]\n [ 2 4 0]\n [ 6 8 10]]");
    }

    /// Regression: the selected diagonal of a `He`/`Ah` unpack is raw (or zero),
    /// never conjugated, even with nonzero imaginary diagonal entries. Covers
    /// the contiguous inner paths, both `uplo`s, on complex data.
    #[test]
    fn test_complex_diagonal() {
        crate::specify_test!("test_complex_diagonal");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        use num::complex::c64;

        // hand-built packed vectors whose diagonal slots carry nonzero imaginary parts
        let packed_l = rt::tensor_from_nested!(
            [c64(1.0, 10.0), c64(4.0, -1.0), c64(5.0, 20.0), c64(7.0, 2.0), c64(8.0, -3.0), c64(9.0, 30.0)],
            &device
        );
        let packed_u = rt::tensor_from_nested!(
            [c64(1.0, 10.0), c64(2.0, -1.0), c64(3.0, 2.0), c64(5.0, 20.0), c64(6.0, -3.0), c64(9.0, 30.0)],
            &device
        );

        // `He`: the diagonal survives exactly; the strict opposite is the conjugate mirror
        let want_he_l = rt::tensor_from_nested!(
            [[c64(1.0, 10.0), c64(4.0, 1.0), c64(7.0, -2.0)], [c64(4.0, -1.0), c64(5.0, 20.0), c64(8.0, 3.0)], [
                c64(7.0, 2.0),
                c64(8.0, -3.0),
                c64(9.0, 30.0)
            ],],
            &device
        );
        let want_he_u = rt::tensor_from_nested!(
            [[c64(1.0, 10.0), c64(2.0, -1.0), c64(3.0, 2.0)], [c64(2.0, 1.0), c64(5.0, 20.0), c64(6.0, -3.0)], [
                c64(3.0, -2.0),
                c64(6.0, 3.0),
                c64(9.0, 30.0)
            ],],
            &device
        );
        assert_eq!(
            format!("{}", packed_l.unpack_tri(FlagUpLo::L, FlagSymm::He)),
            format!("{}", want_he_l),
            "He lower diagonal must stay raw"
        );
        assert_eq!(
            format!("{}", packed_u.unpack_tri(FlagUpLo::U, FlagSymm::He)),
            format!("{}", want_he_u),
            "He upper diagonal must stay raw"
        );

        // `Ah`: the diagonal is zero; the strict opposite is the negated conjugate
        let want_ah_l = rt::tensor_from_nested!(
            [[c64(0.0, 0.0), c64(-4.0, -1.0), c64(-7.0, 2.0)], [c64(4.0, -1.0), c64(0.0, 0.0), c64(-8.0, -3.0)], [
                c64(7.0, 2.0),
                c64(8.0, -3.0),
                c64(0.0, 0.0)
            ],],
            &device
        );
        assert_eq!(
            format!("{}", packed_l.unpack_tri(FlagUpLo::L, FlagSymm::Ah)),
            format!("{}", want_ah_l),
            "Ah lower diagonal must be zero"
        );

        // round trip: pack a matrix with imaginary diagonal entries, then restore with `He`
        let a = rt::tensor_from_nested!(
            [[c64(1.0, 10.0), c64(2.0, 1.0), c64(3.0, -2.0)], [c64(2.0, -1.0), c64(5.0, 20.0), c64(6.0, 3.0)], [
                c64(3.0, 2.0),
                c64(6.0, -3.0),
                c64(9.0, 30.0)
            ],],
            &device
        );
        assert_eq!(format!("{}", a.pack_tril().unpack_tril(FlagSymm::He)), format!("{a}"));
        assert_eq!(format!("{}", a.pack_triu().unpack_triu(FlagSymm::He)), format!("{a}"));
    }

    /// Same diagonal rule through the non-contiguous (general) inner paths: a
    /// strided matrix input for pack, a strided packed input for unpack, both
    /// `uplo`s, against the contiguous results.
    #[test]
    fn test_complex_diagonal_general() {
        crate::specify_test!("test_complex_diagonal_general");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        use num::complex::c64;

        let a = rt::tensor_from_nested!(
            [[c64(1.0, 10.0), c64(2.0, 0.0), c64(3.0, 0.0)], [c64(4.0, 0.0), c64(5.0, 20.0), c64(6.0, 0.0)], [
                c64(7.0, 0.0),
                c64(8.0, 0.0),
                c64(9.0, 30.0)
            ],],
            &device
        );

        // strided matrix input: pack must match the contiguous pack
        let base = rt::tensor_from_nested!(
            [
                [c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)],
                [c64(0.0, 0.0), c64(1.0, 10.0), c64(2.0, 0.0), c64(3.0, 0.0)],
                [c64(0.0, 0.0), c64(4.0, 0.0), c64(5.0, 20.0), c64(6.0, 0.0)],
                [c64(0.0, 0.0), c64(7.0, 0.0), c64(8.0, 0.0), c64(9.0, 30.0)],
            ],
            &device
        );
        let strided = base.i((slice!(1, None), slice!(1, None)));
        assert_eq!(format!("{}", strided.pack_tril()), format!("{}", a.pack_tril()), "general lower pack");
        assert_eq!(format!("{}", strided.pack_triu()), format!("{}", a.pack_triu()), "general upper pack");

        // strided packed input: the hand-built vectors of the contiguous test
        // ride every second slot, and the general path must reproduce the same
        // explicit expectations
        let packed_l = rt::tensor_from_nested!(
            [c64(1.0, 10.0), c64(4.0, -1.0), c64(5.0, 20.0), c64(7.0, 2.0), c64(8.0, -3.0), c64(9.0, 30.0)],
            &device
        );
        let packed_u = rt::tensor_from_nested!(
            [c64(1.0, 10.0), c64(2.0, -1.0), c64(3.0, 2.0), c64(5.0, 20.0), c64(6.0, -3.0), c64(9.0, 30.0)],
            &device
        );
        let want_he_l = rt::tensor_from_nested!(
            [[c64(1.0, 10.0), c64(4.0, 1.0), c64(7.0, -2.0)], [c64(4.0, -1.0), c64(5.0, 20.0), c64(8.0, 3.0)], [
                c64(7.0, 2.0),
                c64(8.0, -3.0),
                c64(9.0, 30.0)
            ],],
            &device
        );
        let want_he_u = rt::tensor_from_nested!(
            [[c64(1.0, 10.0), c64(2.0, -1.0), c64(3.0, 2.0)], [c64(2.0, 1.0), c64(5.0, 20.0), c64(6.0, -3.0)], [
                c64(3.0, -2.0),
                c64(6.0, 3.0),
                c64(9.0, 30.0)
            ],],
            &device
        );
        let mut base_l = rt::asarray(((0..12).map(|i| c64(i as f64, -(i as f64))).collect::<Vec<_>>(), &device));
        let mut target_l = base_l.i_mut(slice!(0, 12, 2));
        target_l.assign(&packed_l);
        let strided_pl = base_l.i(slice!(0, 12, 2));
        let mut base_u = rt::asarray(((0..12).map(|i| c64(i as f64, -(i as f64))).collect::<Vec<_>>(), &device));
        let mut target_u = base_u.i_mut(slice!(1, 12, 2));
        target_u.assign(&packed_u);
        let strided_pu = base_u.i(slice!(1, 12, 2));
        assert_eq!(
            format!("{}", strided_pl.unpack_tril(FlagSymm::He)),
            format!("{}", want_he_l),
            "general lower unpack"
        );
        assert_eq!(
            format!("{}", strided_pu.unpack_triu(FlagSymm::He)),
            format!("{}", want_he_u),
            "general upper unpack"
        );

        // an F-layout (batched) input takes the general path too, and matches
        let batch =
            rt::tensor_from_nested!([[[c64(1.0, 10.0), c64(2.0, 0.0)], [c64(4.0, 0.0), c64(5.0, 20.0)],]], &device);
        let batch_f = batch.to_layout([1, 2, 2].f());
        let packed_f = batch_f.pack_tril();
        assert_eq!(packed_f.shape(), &[1, 3], "packed batch shape");
        assert_eq!(
            format!("{}", packed_f.i(0)),
            format!("{}", a.slice((..2, ..2)).pack_tril()),
            "F-layout general pack"
        );
        let restored_f = packed_f.unpack_tril(FlagSymm::He);
        assert_eq!(
            format!("{}", restored_f.i((0, .., ..))),
            format!("{}", a.slice((..2, ..2)).pack_tril().unpack_tril(FlagSymm::He)),
            "F-layout general unpack"
        );
    }

    #[test]
    fn test_with_output() {
        crate::specify_test!("test_with_output");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], &device);

        // pack: the free function and the method form both write the packed vector
        let mut packed = rt::zeros(([6], &device));
        rt::pack_tri_with_output(&a, FlagUpLo::L, &mut packed);
        assert_eq!(packed.to_vec(), vec![1.0, 4.0, 5.0, 7.0, 8.0, 9.0]);

        let mut packed_u = rt::zeros(([6], &device));
        a.pack_tri_with_output(FlagUpLo::U, &mut packed_u);
        assert_eq!(packed_u.to_vec(), vec![1.0, 2.0, 3.0, 5.0, 6.0, 9.0]);

        // unpack: same values, including an F-layout (non-contiguous under RowMajor) output
        let mut square = rt::zeros(([3, 3], &device));
        rt::unpack_tri_with_output(&packed, FlagUpLo::L, FlagSymm::Sy, &mut square);
        assert_eq!(format!("{square}"), "[[ 1 4 7]\n [ 4 5 8]\n [ 7 8 9]]");

        let mut square_f = rt::zeros(([3, 3], &device)).into_layout(Layout::new(vec![3, 3], vec![1, 3], 0).unwrap());
        packed_u.unpack_tri_with_output(FlagUpLo::U, FlagSymm::N, &mut square_f);
        assert_eq!(format!("{square_f}"), "[[ 1 2 3]\n [ 0 5 6]\n [ 0 0 9]]");

        // shape mismatch is rejected instead of writing out of bounds
        let mut bad_pack = rt::zeros(([5], &device));
        assert!(rt::pack_tri_with_output_f(&a, FlagUpLo::L, &mut bad_pack).is_err());
        let mut bad_unpack = rt::zeros(([2, 2], &device));
        assert!(rt::unpack_tri_with_output_f(&packed, FlagUpLo::L, FlagSymm::Sy, &mut bad_unpack).is_err());

        // a broadcast (stride-0) output would alias elements
        let (storage, _) = rt::zeros(([1], &device)).into_raw_parts();
        let mut broadcast = Tensor::<f64, DeviceType, IxD>::new(storage, Layout::new(vec![6], vec![0], 0).unwrap());
        assert!(rt::pack_tri_with_output_f(&a, FlagUpLo::L, &mut broadcast).is_err());
    }
}
