//! `doc_draft` twins for the [`schur`](rstsr_linalg_traits::traits_def::schur)
//! anchor docstring (`src/docs/schur.md`) and for the [`SchurResult`] docstring
//! in `src/traits_def.rs` (region `schur`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. A general input's `t` and `z`
//! are backend choices (the sign of a 2x2 block, the order of real eigenvalues,
//! the phase of `z`), so the printed values come from inputs that are already in
//! Schur form; the general cases assert only the invariants.

use rstsr::prelude::linalg::SchurResult;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `rt::allclose`.
macro_rules! assert_allclose {
    ($a:expr, $b:expr, $tol:expr) => {{
        let a = $a;
        let b = $b;
        let (av, bv) = (a.view(), b.view());
        assert_eq!(
            av.shape().as_slice(),
            bv.shape().as_slice(),
            "shape mismatch: {:?} vs {:?}",
            av.shape(),
            bv.shape()
        );
        assert!(rt::allclose(&av, &bv, Some($tol)), "element mismatch, shapes {:?} vs {:?}", av.shape(), bv.shape());
    }};
}

/// Shape-checked `zᵀ z == I` for a real `z` within `1e-12`.
macro_rules! assert_orthogonal {
    ($z:expr, $n:expr, $device:expr) => {{
        let z = $z;
        let eye: Tensor<f64, DeviceOpenBLAS, IxD> = rt::eye(($n, $device)).into_dim::<IxD>();
        let ztz = z.t() % z;
        assert_eq!(ztz.shape().as_slice(), eye.shape().as_slice());
        assert!(rt::allclose(&ztz, &eye, Some(1e-12)), "z is not orthogonal:\n{ztz}");
    }};
}

/// Shape-checked `zᴴ z == I` for a complex `z` within `1e-12`.
macro_rules! assert_unitary {
    ($z:expr, $n:expr, $device:expr) => {{
        let z = $z;
        let eye: Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> =
            rt::eye(($n, $device)).into_dim::<IxD>().mapv(|x| num::Complex::new(x, 0.0));
        let zh = rt::conj(z.t());
        let zhz = &zh % z;
        assert_eq!(zhz.shape().as_slice(), eye.shape().as_slice());
        assert!(rt::allclose(&zhz, &eye, Some(1e-12)), "z is not unitary:\n{zhz}");
    }};
}

/// Assert an error variant's primary message (source path/line prefix stripped)
/// against the real captured text and print it.
macro_rules! assert_error_body {
    ($err:expr, $variant:ident, $expected:expr) => {{
        let err = $err;
        let msg = match &err.inner {
            RSTSRError::$variant(msg) => msg,
            _ => panic!("expected RSTSRError::{}, got {err}", stringify!($variant)),
        };
        let tag = concat!("Error::", stringify!($variant), " : ");
        let body = msg.split(tag).nth(1).unwrap_or(msg.as_str()).to_owned();
        println!("{body}");
        assert_eq!(body, $expected);
    }};
}

mod doc_schur {
    use super::*;

    #[test]
    fn doc_schur_real_openblas() {
        let device = DeviceOpenBLAS::default();
        // general real matrix: the factors are backend choices, only the invariants hold
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0], [3, 3].c(), &device));
        let a_before = a.to_owned();
        let result = rt::linalg::schur(&a);
        let t = &result.t;
        let z = &result.z;

        println!("t shape: {:?}", t.shape());
        assert_eq!(format!("{:?}", t.shape()), "[3, 3]");
        println!("z shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[3, 3]");
        println!("sdim: {:?}", result.sdim);
        assert_eq!(format!("{:?}", result.sdim), "None");

        // `t` and `z` keep the input dtype `f64`, and the input is only read
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = t;
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = z;
        assert_allclose!(&a, &a_before, 0.0);

        // `A = z t zᵀ`
        let recon = z % t % z.t();
        assert_allclose!(&recon, &a, 1e-12);
        // `zᵀ z = I`
        assert_orthogonal!(z, 3, &device);

        // this matrix has three distinct real eigenvalues: `t` is upper triangular
        for i in 1..3 {
            for j in 0..i {
                assert!(t[[i, j]].abs() <= 1e-12, "t[{i}, {j}] = {} is not below the diagonal", t[[i, j]]);
            }
        }
    }

    #[test]
    fn doc_schur_real_block_openblas() {
        let device = DeviceOpenBLAS::default();
        // `[[1, -2, 0], [2, 1, 0], [3, 4, 5]]`: one real eigenvalue `5` and the
        // conjugate pair `1 ± 2i`
        let a = rt::asarray((vec![1.0_f64, -2.0, 0.0, 2.0, 1.0, 0.0, 3.0, 4.0, 5.0], [3, 3].c(), &device));
        let result = rt::linalg::schur(&a);
        let t = &result.t;
        let z = &result.z;

        println!("t shape: {:?}", t.shape());
        assert_eq!(format!("{:?}", t.shape()), "[3, 3]");
        println!("z shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[3, 3]");
        println!("sdim: {:?}", result.sdim);
        assert_eq!(format!("{:?}", result.sdim), "None");

        let recon = z % t % z.t();
        assert_allclose!(&recon, &a, 1e-12);
        assert_orthogonal!(z, 3, &device);

        // below the subdiagonal everything is zero
        assert!(t[[2, 0]].abs() <= 1e-12, "t[2, 0] must be zero, got {}", t[[2, 0]]);
        // the complex-conjugate pair is one standardized 2x2 block at (1, 2):
        // equal diagonal entries and opposite-signed off-diagonals
        assert!(t[[2, 1]].abs() > 1e-12, "the 2x2 block must have a nonzero subdiagonal entry");
        assert!(
            (t[[1, 1]] - t[[2, 2]]).abs() <= 1e-12,
            "the 2x2 block is not standardized: {} vs {}",
            t[[1, 1]],
            t[[2, 2]]
        );
        assert!(t[[1, 2]] * t[[2, 1]] < 0.0, "the 2x2 block off-diagonals must have opposite signs");
    }

    #[test]
    fn doc_schur_complex_openblas() {
        let device = DeviceOpenBLAS::default();
        // general complex (c64) matrix
        let a = rt::asarray((
            vec![
                num::Complex::new(1.0, 2.0),
                num::Complex::new(2.0, -1.0),
                num::Complex::new(0.0, 1.0),
                num::Complex::new(3.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let a_before = a.to_owned();
        let result = rt::linalg::schur(&a);
        let t = &result.t;
        let z = &result.z;

        println!("t shape: {:?}", t.shape());
        assert_eq!(format!("{:?}", t.shape()), "[2, 2]");
        println!("z shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[2, 2]");
        println!("sdim: {:?}", result.sdim);
        assert_eq!(format!("{:?}", result.sdim), "None");

        // the complex dtype is preserved and the input is only read
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = t;
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = z;
        assert_allclose!(&a, &a_before, 0.0);

        // `A = z t zᴴ`
        let zh = rt::conj(z.t());
        let recon = z % t % &zh;
        assert_allclose!(&recon, &a, 1e-12);
        // `zᴴ z = I`
        assert_unitary!(z, 2, &device);
        // `t` is upper triangular
        assert!(t[[1, 0]].norm() <= 1e-12, "t[1, 0] must be zero, got {}", t[[1, 0]]);
    }

    #[test]
    fn doc_schur_printed_openblas() {
        let device = DeviceOpenBLAS::default();

        // upper triangular real input is already in real Schur form: `T = A`, `Z = I`
        let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));
        let result = rt::linalg::schur(&a);
        println!("t:\n{}", result.t);
        assert_eq!(format!("{}", result.t), "[[ 1 2]\n [ 0 3]]");
        println!("z:\n{}", result.z);
        assert_eq!(format!("{}", result.z), "[[ 1 0]\n [ 0 1]]");
        println!("t shape: {:?}", result.t.shape());
        assert_eq!(format!("{:?}", result.t.shape()), "[2, 2]");
        println!("z shape: {:?}", result.z.shape());
        assert_eq!(format!("{:?}", result.z.shape()), "[2, 2]");
        println!("sdim: {:?}", result.sdim);
        assert_eq!(format!("{:?}", result.sdim), "None");
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &result.t;
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &result.z;

        // a standardized 2x2 block: the rotation matrix `[[0, -1], [1, 0]]`
        // already is the real Schur form of its own complex-conjugate pair
        let rotation = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let rot = rt::linalg::schur(&rotation);
        println!("rotation t:\n{}", rot.t);
        assert_eq!(format!("{}", rot.t), "[[ 0 -1]\n [ 1 0]]");
        println!("rotation z:\n{}", rot.z);
        assert_eq!(format!("{}", rot.z), "[[ 1 0]\n [ 0 1]]");
        let recon = &rot.z % &rot.t % rot.z.t();
        assert_allclose!(&recon, &rotation, 1e-12);

        // a 3x3 matrix already in real Schur form: the standardized 2x2 block
        // for the conjugate pair `±i` and the 1x1 block `2`
        let block = rt::asarray((vec![0.0_f64, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device));
        let bresult = rt::linalg::schur(&block);
        println!("block t:\n{}", bresult.t);
        assert_eq!(format!("{}", bresult.t), "[[ 0 -1 0]\n [ 1 0 0]\n [ 0 0 2]]");
        println!("block z:\n{}", bresult.z);
        assert_eq!(format!("{}", bresult.z), "[[ 1 0 0]\n [ 0 1 0]\n [ 0 0 1]]");
        println!("block t shape: {:?}", bresult.t.shape());
        assert_eq!(format!("{:?}", bresult.t.shape()), "[3, 3]");
        println!("block z shape: {:?}", bresult.z.shape());
        assert_eq!(format!("{:?}", bresult.z.shape()), "[3, 3]");
        println!("block sdim: {:?}", bresult.sdim);
        assert_eq!(format!("{:?}", bresult.sdim), "None");

        // complex upper triangular input: `T = A`, `Z = I`, printed as `a+bi`
        let complex = rt::asarray((
            vec![
                num::Complex::new(1.0, 1.0),
                num::Complex::new(2.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(3.0, -1.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let cresult = rt::linalg::schur(&complex);
        println!("complex t:\n{}", cresult.t);
        assert_eq!(format!("{}", cresult.t), "[[ 1+1i 2+0i]\n [ 0+0i 3-1i]]");
        println!("complex z:\n{}", cresult.z);
        assert_eq!(format!("{}", cresult.z), "[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");
        println!("complex t shape: {:?}", cresult.t.shape());
        assert_eq!(format!("{:?}", cresult.t.shape()), "[2, 2]");
        println!("complex z shape: {:?}", cresult.z.shape());
        assert_eq!(format!("{:?}", cresult.z.shape()), "[2, 2]");
        println!("complex sdim: {:?}", cresult.sdim);
        assert_eq!(format!("{:?}", cresult.sdim), "None");
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = &cresult.t;
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = &cresult.z;
    }

    #[test]
    fn doc_schur_conversions_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));

        // `(t, z)`: the 2-tuple conversion drops `sdim`; converting back sets `None`
        let (t, z): (Tensor<f64, DeviceOpenBLAS, IxD>, Tensor<f64, DeviceOpenBLAS, IxD>) = rt::linalg::schur(&a).into();
        println!("(t, z) t:\n{t}");
        assert_eq!(format!("{t}"), "[[ 1 2]\n [ 0 3]]");
        let rebuilt = SchurResult::from((t, z));
        println!("rebuilt sdim: {:?}", rebuilt.sdim);
        assert_eq!(format!("{:?}", rebuilt.sdim), "None");
        println!("rebuilt t:\n{}", rebuilt.t);
        assert_eq!(format!("{}", rebuilt.t), "[[ 1 2]\n [ 0 3]]");

        // `(t, z, sdim)`: the 3-tuple conversion carries `sdim` in both directions
        let original = rt::linalg::schur(&a);
        assert!(original.sdim.is_none());
        let (t3, z3, sdim3) = original.into();
        println!("(t, z, sdim) sdim: {:?}", sdim3);
        assert_eq!(format!("{:?}", sdim3), "None");
        let rebuilt3: SchurResult<_, _, Option<usize>> = (t3, z3, sdim3).into();
        println!("rebuilt3 t:\n{}", rebuilt3.t);
        assert_eq!(format!("{}", rebuilt3.t), "[[ 1 2]\n [ 0 3]]");
        println!("rebuilt3 sdim: {:?}", rebuilt3.sdim);
        assert_eq!(format!("{:?}", rebuilt3.sdim), "None");

        // a non-`None` `sdim` survives the 3-tuple and is dropped by the 2-tuple
        let marked: SchurResult<_, _, Option<usize>> = (a.to_owned(), a.to_owned(), Some(2usize)).into();
        assert_eq!(marked.sdim, Some(2));
        let (t4, z4, sdim4) = marked.into();
        println!("marked sdim: {:?}", sdim4);
        assert_eq!(format!("{:?}", sdim4), "Some(2)");
        let marked_again: SchurResult<_, _, Option<usize>> = (t4, z4, sdim4).into();
        assert_eq!(marked_again.sdim, Some(2));
        let (t5, _z5): (Tensor<f64, DeviceOpenBLAS, IxD>, Tensor<f64, DeviceOpenBLAS, IxD>) = marked_again.into();
        println!("2-tuple from marked t:\n{t5}");
        assert_eq!(format!("{t5}"), "[[ 1 2]\n [ 0 3]]");

        // both conversions are infallible: no `panic!`/`unwrap` path exists in
        // the four `From` impls, so none of the calls above can panic
    }

    #[test]
    fn doc_schur_stack_orders_openblas() {
        // three matrices: `[[1, 2], [3, 4]]`, `[[4, 5], [6, 8]]`, and the
        // rotation `[[0, -1], [1, 0]]`; the flat data is laid out for each order
        let row_data = vec![1.0_f64, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 8.0, 0.0, -1.0, 1.0, 0.0];
        let col_data = vec![1.0_f64, 3.0, 2.0, 4.0, 4.0, 6.0, 5.0, 8.0, 0.0, 1.0, -1.0, 0.0];

        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);

        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));

        let row = rt::linalg::schur(&a_row);
        let col = rt::linalg::schur(&a_col);

        println!("row-major t shape: {:?}", row.t.shape());
        assert_eq!(format!("{:?}", row.t.shape()), "[3, 2, 2]");
        println!("row-major z shape: {:?}", row.z.shape());
        assert_eq!(format!("{:?}", row.z.shape()), "[3, 2, 2]");
        println!("column-major t shape: {:?}", col.t.shape());
        assert_eq!(format!("{:?}", col.t.shape()), "[2, 2, 3]");
        println!("column-major z shape: {:?}", col.z.shape());
        assert_eq!(format!("{:?}", col.z.shape()), "[2, 2, 3]");
        println!("row-major sdim: {:?}", row.sdim);
        assert_eq!(format!("{:?}", row.sdim), "None");
        println!("column-major sdim: {:?}", col.sdim);
        assert_eq!(format!("{:?}", col.sdim), "None");

        // the same matrices in both orders give the same factors; a tensor
        // from the row-major device cannot be passed to `allclose` against one
        // from the column-major device (device mismatch), so the cross-order
        // comparison is element-wise, and each order's reconstruction and
        // orthogonality use its own device
        for k in 0..3 {
            let ar = a_row.i((k, .., ..)).to_owned();
            let ac = a_col.i((.., .., k)).to_owned();
            assert_eq!(ar.shape().as_slice(), ac.shape().as_slice());
            for i in 0..2 {
                for j in 0..2 {
                    assert!((ar[[i, j]] - ac[[i, j]]).abs() <= 1e-12, "slot {k} input [{i}, {j}] differs");
                }
            }

            let tr = row.t.i((k, .., ..)).to_owned();
            let zr = row.z.i((k, .., ..)).to_owned();
            let tc = col.t.i((.., .., k)).to_owned();
            let zc = col.z.i((.., .., k)).to_owned();
            assert_eq!(tr.shape().as_slice(), tc.shape().as_slice());
            for i in 0..2 {
                for j in 0..2 {
                    assert!((tr[[i, j]] - tc[[i, j]]).abs() <= 1e-12, "slot {k} t [{i}, {j}] differs");
                    assert!((zr[[i, j]] - zc[[i, j]]).abs() <= 1e-12, "slot {k} z [{i}, {j}] differs");
                }
            }

            // row-major orders: reconstruction and orthogonality on `row_device`
            let recon_r = &zr % &tr % zr.t();
            assert_allclose!(&recon_r, &ar, 1e-12);
            let eye_r: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::eye((2, &row_device)).into_dim::<Ix2>();
            let ztz_r = zr.t() % &zr;
            assert_eq!(ztz_r.shape().as_slice(), eye_r.shape().as_slice());
            assert!(rt::allclose(&ztz_r, &eye_r, Some(1e-12)), "slot {k} z is not orthogonal (row):\n{ztz_r}");

            // column-major orders: reconstruction and orthogonality on `col_device`
            let recon_c = &zc % &tc % zc.t();
            assert_allclose!(&recon_c, &ac, 1e-12);
            let eye_c: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::eye((2, &col_device)).into_dim::<Ix2>();
            let ztz_c = zc.t() % &zc;
            assert_eq!(ztz_c.shape().as_slice(), eye_c.shape().as_slice());
            assert!(rt::allclose(&ztz_c, &eye_c, Some(1e-12)), "slot {k} z is not orthogonal (col):\n{ztz_c}");
        }

        // the rotation slot is already in Schur form, so its printed factors
        // are stable (`T = A`, `Z = I`) under both orders
        assert_eq!(format!("{}", row.t.i((2, .., ..))), "[[ 0 -1]\n [ 1 0]]");
        assert_eq!(format!("{}", row.z.i((2, .., ..))), "[[ 1 0]\n [ 0 1]]");
        assert_eq!(format!("{}", col.t.i((.., .., 2))), "[[ 0 -1]\n [ 1 0]]");
        assert_eq!(format!("{}", col.z.i((.., .., 2))), "[[ 1 0]\n [ 0 1]]");
    }

    #[test]
    fn doc_schur_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        // general real 2x2: the Schur form differs from the input, so the
        // in-place destruction is observable
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let a_before = a.to_owned();

        // `&a`: only read; the outputs are fresh buffers
        let result = rt::linalg::schur(&a);
        assert_allclose!(&a, &a_before, 0.0);
        assert_ne!(result.t.storage().as_ptr(), a.storage().as_ptr());
        assert_ne!(result.z.storage().as_ptr(), a.storage().as_ptr());
        assert_ne!(result.t.storage().as_ptr(), result.z.storage().as_ptr());
        assert_allclose!(&(&result.z % &result.t % result.z.t()), &a, 1e-12);
        println!("read-only input after the call:\n{a}");
        assert_eq!(format!("{a}"), "[[ 1 2]\n [ 3 4]]");
        println!("read-only t shape: {:?}", result.t.shape());
        assert_eq!(format!("{:?}", result.t.shape()), "[2, 2]");
        println!("read-only z shape: {:?}", result.z.shape());
        assert_eq!(format!("{:?}", result.z.shape()), "[2, 2]");

        // `a.view()`: the same read-only treatment
        let view_result = rt::linalg::schur(a.view());
        assert_allclose!(&a, &a_before, 0.0);
        assert_ne!(view_result.t.storage().as_ptr(), a.storage().as_ptr());
        assert_ne!(view_result.z.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(&(&view_result.z % &view_result.t % view_result.z.t()), &a, 1e-12);

        // an in-order mutable view is consumed as scratch: the caller's buffer
        // keeps the same address and now holds the Schur form `t`; the outputs
        // are fresh buffers
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let m_result = rt::linalg::schur(m.view_mut());
        assert_eq!(m.storage().as_ptr(), m_ptr);
        assert_ne!(m_result.t.storage().as_ptr(), m_ptr);
        assert_ne!(m_result.z.storage().as_ptr(), m_ptr);
        assert_allclose!(&m, &m_result.t, 0.0);
        assert!(!rt::allclose(&m, &a, None), "the in-order mutable input must be destroyed");
        assert_allclose!(&m_result.t, &result.t, 1e-12);
        assert_allclose!(&m_result.z, &result.z, 1e-12);

        // an off-order mutable view (F-contiguous under a RowMajor device) is
        // copied into a work buffer and only read: the caller's buffer is untouched
        let mut off = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].f(), &device));
        let off_before = off.to_owned();
        let off_ptr = off.storage().as_ptr();
        let off_result = rt::linalg::schur(off.view_mut());
        assert_eq!(off.storage().as_ptr(), off_ptr);
        assert_allclose!(&off, &off_before, 0.0);
        assert_allclose!(&off, &a, 0.0);
        assert_ne!(off_result.t.storage().as_ptr(), off_ptr);
        assert_ne!(off_result.z.storage().as_ptr(), off_ptr);
        assert_allclose!(&(&off_result.z % &off_result.t % off_result.z.t()), &off, 1e-12);
        assert_allclose!(&off_result.t, &result.t, 1e-12);
        assert_allclose!(&off_result.z, &result.z, 1e-12);

        // an owned in-order input is consumed as scratch; the outputs are fresh
        // buffers, not the input's allocation
        let owned = a.to_owned();
        let old_ptr = owned.storage().as_ptr();
        let owned_result = rt::linalg::schur(owned);
        assert_ne!(owned_result.t.storage().as_ptr(), old_ptr);
        assert_ne!(owned_result.z.storage().as_ptr(), old_ptr);
        assert_allclose!(&(&owned_result.z % &owned_result.t % owned_result.z.t()), &a, 1e-12);
    }

    #[test]
    fn doc_schur_zero_size_openblas() {
        for order in [RowMajor, ColMajor] {
            let mut dev = DeviceOpenBLAS::default();
            dev.set_default_order(order);

            // zero-size matrix
            let empty = rt::full_f(([0usize, 0], 0.0_f64, &dev)).unwrap();
            let result = rt::linalg::schur(&empty);
            println!("{order:?} zero-size t shape: {:?}", result.t.shape());
            assert_eq!(format!("{:?}", result.t.shape()), "[0, 0]");
            println!("{order:?} zero-size z shape: {:?}", result.z.shape());
            assert_eq!(format!("{:?}", result.z.shape()), "[0, 0]");
            println!("{order:?} zero-size sdim: {:?}", result.sdim);
            assert_eq!(format!("{:?}", result.sdim), "None");

            // non-empty batch of zero-size slices
            let zero_slices = rt::full_f((
                match order {
                    RowMajor => vec![2usize, 0, 0],
                    ColMajor => vec![0usize, 0, 2],
                },
                0.0_f64,
                &dev,
            ))
            .unwrap();
            let zresult = rt::linalg::schur(&zero_slices);
            let expected_zero = match order {
                RowMajor => "[2, 0, 0]",
                ColMajor => "[0, 0, 2]",
            };
            println!("{order:?} zero-slice batch t shape: {:?}", zresult.t.shape());
            assert_eq!(format!("{:?}", zresult.t.shape()), expected_zero);
            println!("{order:?} zero-slice batch z shape: {:?}", zresult.z.shape());
            assert_eq!(format!("{:?}", zresult.z.shape()), expected_zero);

            // empty batch of non-zero 2x2 matrices
            let empty_batch = rt::full_f((
                match order {
                    RowMajor => vec![0usize, 2, 2],
                    ColMajor => vec![2usize, 2, 0],
                },
                0.0_f64,
                &dev,
            ))
            .unwrap();
            let bresult = rt::linalg::schur(&empty_batch);
            let expected_batch = match order {
                RowMajor => "[0, 2, 2]",
                ColMajor => "[2, 2, 0]",
            };
            println!("{order:?} empty-batch t shape: {:?}", bresult.t.shape());
            assert_eq!(format!("{:?}", bresult.t.shape()), expected_batch);
            println!("{order:?} empty-batch z shape: {:?}", bresult.z.shape());
            assert_eq!(format!("{:?}", bresult.z.shape()), expected_batch);
            println!("{order:?} empty-batch sdim: {:?}", bresult.sdim);
            assert_eq!(format!("{:?}", bresult.sdim), "None");
        }
    }

    #[test]
    fn doc_schur_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // not square: a 2x3 matrix
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::schur_f(&nonsquare).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "schur: the matrix must be square, got 2x3 : n = 2 not equal to m = 3");

        // fewer than two dimensions: a 1-D tensor
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::schur_f(&vector).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // a batch of non-square slices fails with the same layout error
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::schur_f(&batch).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "schur: the matrix must be square, got 2x3 : n = 2 not equal to m = 3");
    }

    #[test]
    fn doc_schur_docstring_lines_openblas() {
        // the exact lines displayed in `src/docs/schur.md`
        use num::Complex;
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let result = rt::linalg::schur(&a);
        let l1 = format!("t:\n{}", result.t);
        println!("{l1}");
        assert_eq!(l1, "t:\n[[ 0 -1]\n [ 1 0]]");
        let l2 = format!("z:\n{}", result.z);
        println!("{l2}");
        assert_eq!(l2, "z:\n[[ 1 0]\n [ 0 1]]");
        let l3 = format!("sdim: {:?}", result.sdim);
        println!("{l3}");
        assert_eq!(l3, "sdim: None");

        let ci = Complex::<f64>::new;
        let ac = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let rc = rt::linalg::schur(&ac);
        let l4 = format!("t:\n{}", rc.t);
        println!("{l4}");
        assert_eq!(l4, "t:\n[[ 1+1i 2+0i]\n [ 0+0i 3-1i]]");
        let l5 = format!("z:\n{}", rc.z);
        println!("{l5}");
        assert_eq!(l5, "z:\n[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");

        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![0.0_f64, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0];
        let col_data = vec![0.0_f64, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let row = rt::linalg::schur(&a_row);
        let col = rt::linalg::schur(&a_col);
        let l6 = format!("row-major t shape: {:?}", row.t.shape());
        println!("{l6}");
        assert_eq!(l6, "row-major t shape: [3, 2, 2]");
        let l7 = format!("column-major t shape: {:?}", col.t.shape());
        println!("{l7}");
        assert_eq!(l7, "column-major t shape: [2, 2, 3]");
        let l8 = format!("row-major z shape: {:?}", row.z.shape());
        println!("{l8}");
        assert_eq!(l8, "row-major z shape: [3, 2, 2]");
        let l9 = format!("column-major z shape: {:?}", col.z.shape());
        println!("{l9}");
        assert_eq!(l9, "column-major z shape: [2, 2, 3]");
    }
}
