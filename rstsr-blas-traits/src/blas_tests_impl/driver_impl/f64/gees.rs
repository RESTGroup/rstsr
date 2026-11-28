//! Driver tests of `?GEES` (the unsorted Schur decomposition): layouts,
//! relations, in-place identity, zero-size, and the 1024 spectrum
//! fingerprints (the Schur factors themselves are not portable across LAPACK
//! builds — the spectrum is).

use super::geev::{assert_destroyed_in_place, assert_same_spectrum, assert_untouched, data_c64, data_f64, make_case};
use super::*;
use duplicate::duplicate_item;
use rstsr_blas_traits::lapack_eig::*;

#[allow(non_camel_case_types)]
type c64 = num::Complex<f64>;

const ATOL: f64 = 1e-10;

/// The spectrum read from the quasi-triangular real Schur form `T` (1x1
/// blocks and standardized 2x2 blocks `[a b; c a]`, `b·c < 0`).
fn spectrum_from_real_t(t: &Tensor<f64, DeviceBLAS, Ix2>) -> Vec<c64> {
    let n = t.shape()[0];
    let mut w = Vec::new();
    let mut j = 0;
    while j < n {
        let a = t[[j, j]];
        if j == n - 1 || t[[j + 1, j]] == 0.0 {
            w.push(c64::new(a, 0.0));
            j += 1;
        } else {
            let b = t[[j, j + 1]];
            let c = t[[j + 1, j]];
            let im = (-b * c).sqrt();
            w.push(c64::new(a, im));
            w.push(c64::new(a, -im));
            j += 2;
        }
    }
    w
}

fn sorted_spectrum_fp(w: &[c64]) -> (f64, f64) {
    let device = DeviceBLAS::default();
    let mut re: Vec<f64> = w.iter().map(|x| x.re).collect();
    re.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut im: Vec<f64> = w.iter().map(|x| x.im.abs()).collect();
    im.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let fp_re = fingerprint(&rt::asarray((re, &device)));
    let fp_im = fingerprint(&rt::asarray((im, &device)));
    (fp_re, fp_im)
}

/// The complex spectrum fingerprints `fp(sort |w|)`, `fp(sort re w)`,
/// `fp(sort im w)` (build-portable).
fn sorted_c64_spectrum_fp(w: &[c64]) -> (f64, f64, f64) {
    let device = DeviceBLAS::default();
    let fp = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        fingerprint(&rt::asarray((v, &device)))
    };
    (
        fp(w.iter().map(|x| x.norm()).collect()),
        fp(w.iter().map(|x| x.re).collect()),
        fp(w.iter().map(|x| x.im).collect()),
    )
}

/// Parity of the factors and the spectrum with the reference run, read
/// elementwise (the reference is produced with the device in another default
/// order, which `same_device` distinguishes).
fn assert_same_factors<T>(
    t0: &Tensor<T, DeviceBLAS, Ix2>,
    z0: &Tensor<T, DeviceBLAS, Ix2>,
    w0: &[c64],
    t: &Tensor<T, DeviceBLAS, Ix2>,
    z: &Tensor<T, DeviceBLAS, Ix2>,
    w: &[c64],
    what: &str,
) where
    T: rstsr_blas_traits::prelude_dev::BlasFloat + num::complex::ComplexFloat<Real = f64> + std::fmt::Debug,
{
    for i in 0..t.shape()[0] {
        for j in 0..t.shape()[1] {
            let (t0ij, tij) = (t0[[i, j]], t[[i, j]]);
            assert!(
                (t0ij - tij).abs() < ATOL,
                "{what}: T[{i}, {j}] parity with the reference run: {t0ij:?} vs {tij:?}"
            );
            let (z0ij, zij) = (z0[[i, j]], z[[i, j]]);
            assert!(
                (z0ij - zij).abs() < ATOL,
                "{what}: Z[{i}, {j}] parity with the reference run: {z0ij:?} vs {zij:?}"
            );
        }
    }
    assert_same_spectrum(w0, w, what);
}

/// The real-form identities: `A = Z T Zᵀ`, `Zᵀ Z = I`, `T` quasi-triangular
/// with standardized 2x2 blocks, `det(A) = ∏ w`.
fn assert_real_relations(
    a: &Tensor<f64, DeviceBLAS, Ix2>,
    t: &Tensor<f64, DeviceBLAS, Ix2>,
    z: &Tensor<f64, DeviceBLAS, Ix2>,
    what: &str,
) {
    let n = a.shape()[0];
    let eye: Tensor<f64, DeviceBLAS, Ix2> = rt::eye_f((n, z.device())).unwrap().into_dim::<Ix2>();
    let unitary = rt::matmul(z.view(), z.view().t());
    assert!(rt::allclose(unitary.view(), eye.view(), Some(ATOL)), "{what}: Z is not orthogonal");
    let recon = rt::matmul(rt::matmul(z.view(), t.view()), z.view().t());
    assert!(rt::allclose(recon.view(), a.view(), Some(ATOL)), "{what}: A != Z T Zᵀ");
    // quasi-triangular: everything below the first sub-diagonal is zero
    for j in 0..n {
        for i in (j + 2)..n {
            assert_eq!(t[[i, j]], 0.0, "{what}: T[{i}, {j}] below the sub-diagonal");
        }
    }
    // the 2x2 blocks are standardized: equal diagonal entries, b·c < 0
    let mut j = 0;
    while j < n {
        if j == n - 1 || t[[j + 1, j]] == 0.0 {
            j += 1;
        } else {
            assert!(
                (t[[j, j]] - t[[j + 1, j + 1]]).abs() < ATOL && t[[j, j + 1]] * t[[j + 1, j]] < 0.0,
                "{what}: block at {j} is not standardized"
            );
            j += 2;
        }
    }
}

/// The complex-form identities: `A = Z T Zᴴ`, `Zᴴ Z = I`, `T` triangular.
fn assert_complex_relations(
    a: &Tensor<c64, DeviceBLAS, Ix2>,
    t: &Tensor<c64, DeviceBLAS, Ix2>,
    z: &Tensor<c64, DeviceBLAS, Ix2>,
    what: &str,
) {
    let n = a.shape()[0];
    let mut eye = rt::zeros_f(([n, n], z.device())).unwrap().into_dim::<Ix2>();
    for i in 0..n {
        eye[[i, i]] = c64::new(1.0, 0.0);
    }
    let unitary = rt::matmul(z.view().conj().t(), z.view());
    assert!(rt::allclose(unitary.view(), eye.view(), Some(ATOL)), "{what}: Z is not unitary");
    let recon = rt::matmul(rt::matmul(z.view(), t.view()), z.view().conj().t());
    assert!(rt::allclose(recon.view(), a.view(), Some(ATOL)), "{what}: A != Z T Zᴴ");
    for j in 0..n {
        for i in (j + 1)..n {
            assert_eq!(t[[i, j]], c64::new(0.0, 0.0), "{what}: T[{i}, {j}] below the diagonal");
        }
    }
}

#[test]
fn test_dgees() {
    let device = DeviceBLAS::default();
    let a_vec = get_vec::<f64>('a');
    let a = rt::asarray((&a_vec[..1024 * 1024], [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();

    // the builder keeps T in the consumed buffer; vectors on by default
    let (t_buf, w, vs) = DGEES::default().a(a.view()).build().unwrap().run().unwrap();
    let vs = vs.unwrap().into_owned();
    assert_eq!(t_buf.view().shape(), &[1024, 1024]);
    assert_eq!(w.shape(), &[1024]);
    assert_eq!(vs.shape(), &[1024, 1024]);

    // the spectrum fingerprint (build-portable); the factors are not
    let (fp_re, fp_im) = sorted_spectrum_fp(w.raw());
    assert!((fp_re - -36.38065213199079).abs() < 1e-8, "dgees 1024: fp(re) = {fp_re:.17}");
    assert!((fp_im - -19.62391280169458).abs() < 1e-8, "dgees 1024: fp(im) = {fp_im:.17}");

    // the spectrum read from T agrees with the driver's w
    let t = t_buf.into_owned();
    let w_from_t = spectrum_from_real_t(&t);
    assert_same_spectrum(&w_from_t, w.raw(), "dgees 1024");
    assert_real_relations(&a, &t, &vs, "dgees 1024");
}

#[test]
fn test_dgees_relations() {
    let device = DeviceBLAS::default();
    // deterministic small input with a known conjugate pair
    let a: Tensor<f64, DeviceBLAS, Ix2> =
        rt::asarray((vec![2.0, 1.0, 3.0, 4.0, -1.0, 2.0, 0.0, 1.0, 1.0], [3, 3].c(), &device))
            .into_dim::<Ix2>()
            .into_owned();
    let (t_buf, w, vs) = DGEES::default().a(a.view()).build().unwrap().run().unwrap();
    let t = t_buf.into_owned();
    let vs = vs.unwrap().into_owned();
    assert_real_relations(&a, &t, &vs, "dgees small");
    // the conjugate pairs are consecutive (positive imaginary part first)
    let mut j = 0;
    while j < 3 {
        if w[[j]].im == 0.0 {
            j += 1;
        } else {
            assert!(w[[j]].im > 0.0 && w[[j + 1]] == w[[j]].conj(), "pair at {j}");
            j += 2;
        }
    }
    // det(A) = prod w (permutation-free)
    // cofactor expansion of [[2, 1, 3], [4, -1, 2], [0, 1, 1]]
    let det_a = 2.0 * (-1.0 - 2.0) - 1.0 * 4.0 + 3.0 * 4.0;
    let det_w: c64 = w.iter().product();
    assert!((det_w - c64::new(det_a, 0.0)).norm() < ATOL, "det(A) != prod w: {det_w} vs {det_a}");
}

#[test]
fn test_dgees_in_place() {
    let mut device = DeviceBLAS::default();
    let v = get_vec::<f64>('b')[..36].to_vec();
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        // an owned in-order mutable input is written through (destroyed)
        let mut a = rt::asarray((v.clone(), [6, 6], &device)).into_dim::<Ix2>();
        let snapshot = a.clone();
        {
            let a_ref: TensorReference<'_, f64, DeviceBLAS, Ix2> = a.view_mut().into();
            DGEES::default().a(a_ref).build().unwrap().run().unwrap();
        }
        assert!(
            !rt::allclose(a.view(), snapshot.view(), None),
            "owned in-order input must be destroyed in place ({order:?})"
        );

        // a view is never written through
        let a = rt::asarray((v.clone(), [6, 6], &device)).into_dim::<Ix2>();
        let snapshot = a.clone();
        DGEES::default().a(a.view()).build().unwrap().run().unwrap();
        assert!(rt::allclose(&a, &snapshot, None), "a view must be untouched ({order:?})");
    }
}

#[test]
fn test_zgees() {
    let device = DeviceBLAS::default();
    let a_vec = get_vec::<c64>('a');
    let a = rt::asarray((&a_vec[..1024 * 1024], [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let (t_buf, w, vs) = ZGEES::default().a(a.view()).build().unwrap().run().unwrap();
    let vs = vs.unwrap().into_owned();
    let t = t_buf.into_owned();

    // the spectrum is the diagonal of the triangular T; fingerprint it (build-portable)
    let (fp_abs, fp_re, fp_im) = sorted_c64_spectrum_fp(w.raw());
    assert!((fp_abs - -31.210756124388425).abs() < 1e-8, "zgees 1024: fp(|w|) = {fp_abs:.17}");
    assert!((fp_re - -53.51484095090815).abs() < 1e-8, "zgees 1024: fp(re w) = {fp_re:.17}");
    assert!((fp_im - -50.617189909624344).abs() < 1e-8, "zgees 1024: fp(im w) = {fp_im:.17}");
    assert_same_spectrum(w.raw(), t.view().diag().raw(), "zgees 1024");
    assert_complex_relations(&a, &t, &vs, "zgees 1024");
}

#[test]
fn test_dgees_vectors_off() {
    let device = DeviceBLAS::default();
    let v = &get_vec::<f64>('a')[..64];
    let a = rt::asarray((v.to_vec(), [8, 8].c(), &device)).into_dim::<Ix2>().into_owned();
    let (t_buf, w, vs) = DGEES::default().a(a.view()).vectors(false).build().unwrap().run().unwrap();
    assert!(vs.is_none(), "vectors = false must return no Z");
    // the same T and w as with vectors
    let a = rt::asarray((v.to_vec(), [8, 8].c(), &device)).into_dim::<Ix2>().into_owned();
    let (t_ref, w_ref, vs_ref) = DGEES::default().a(a.view()).build().unwrap().run().unwrap();
    assert_eq!(t_buf.into_owned().raw(), t_ref.into_owned().raw(), "T must not depend on vectors");
    assert_eq!(w.raw(), w_ref.raw(), "w must not depend on vectors");
    assert!(vs_ref.is_some());
}

#[test]
fn test_zgees_vectors_off() {
    let device = DeviceBLAS::default();
    let v = &get_vec::<c64>('a')[..64];
    let a = rt::asarray((v.to_vec(), [8, 8].c(), &device)).into_dim::<Ix2>().into_owned();
    let (t_buf, w, vs) = ZGEES::default().a(a.view()).vectors(false).build().unwrap().run().unwrap();
    assert!(vs.is_none(), "vectors = false must return no Z");
    // the same T and w as with vectors
    let a = rt::asarray((v.to_vec(), [8, 8].c(), &device)).into_dim::<Ix2>().into_owned();
    let (t_ref, w_ref, vs_ref) = ZGEES::default().a(a.view()).build().unwrap().run().unwrap();
    assert_eq!(t_buf.into_owned().raw(), t_ref.into_owned().raw(), "T must not depend on vectors");
    assert_eq!(w.raw(), w_ref.raw(), "w must not depend on vectors");
    assert!(vs_ref.is_some());
}

/// The layout matrix (skill `lapacke-translation` §4): every layout case ×
/// both device orders × the small sizes. An immutable view is copied and left
/// intact; a mutable view is written through for every layout, the result is
/// the caller's buffer (padding intact); `T`, `Z` and `w` are at parity with a
/// reference run of the same matrix on a column-major device (the direct
/// FFI path). A transposed square layout is a contiguous order, so the
/// contiguous cases cover it.
#[duplicate_item(
    name                       case          driver  data_fn     relations               ;
    [test_dgees_layout_f_contig   ] ["f-contig"] [DGEES] [data_f64] [assert_real_relations   ];
    [test_dgees_layout_f_padded   ] ["f-padded"] [DGEES] [data_f64] [assert_real_relations   ];
    [test_dgees_layout_c_contig   ] ["c-contig"] [DGEES] [data_f64] [assert_real_relations   ];
    [test_dgees_layout_c_padded   ] ["c-padded"] [DGEES] [data_f64] [assert_real_relations   ];
    [test_dgees_layout_non_contig ] ["non-contig"] [DGEES] [data_f64] [assert_real_relations   ];
    [test_zgees_layout_f_contig   ] ["f-contig"] [ZGEES] [data_c64] [assert_complex_relations];
    [test_zgees_layout_f_padded   ] ["f-padded"] [ZGEES] [data_c64] [assert_complex_relations];
    [test_zgees_layout_c_contig   ] ["c-contig"] [ZGEES] [data_c64] [assert_complex_relations];
    [test_zgees_layout_c_padded   ] ["c-padded"] [ZGEES] [data_c64] [assert_complex_relations];
    [test_zgees_layout_non_contig ] ["non-contig"] [ZGEES] [data_c64] [assert_complex_relations];
)]
#[test]
fn name() {
    let data = data_fn(6, 6);
    let mut device = DeviceBLAS::default();
    let prev_order = device.default_order();
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        for n in [1usize, 2, 3, 5, 6] {
            let what = format!("{} {:?} n = {}", case, order, n);
            // the reference run of the same logical matrix on a column-major device
            // (copied to Fortran order, then the direct FFI path)
            let a = make_case(&data, case, n, n, &device);
            let mut logical = Vec::with_capacity(n * n);
            for i in 0..n {
                for j in 0..n {
                    logical.push(a[[i, j]]);
                }
            }
            device.set_default_order(ColMajor);
            let a0 = rt::asarray((logical, [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
            let (t0, w0, vs0) = driver::default().a(a0.view()).build().unwrap().run().unwrap();
            device.set_default_order(order);
            let (t0, z0) = (t0.into_owned(), vs0.unwrap().into_owned());
            relations(&a0, &t0, &z0, &what);

            // an immutable view is copied by the driver: the input stays intact
            let snapshot = a.raw().clone();
            let (t_buf, w, vs) = driver::default().a(a.view()).build().unwrap().run().unwrap();
            assert_untouched(&what, &snapshot, &a);
            let (t, z) = (t_buf.into_owned(), vs.unwrap().into_owned());
            assert_same_factors(&t0, &z0, w0.raw(), &t, &z, w.raw(), &what);
            relations(&a, &t, &z, &what);

            // a mutable view is written through for every layout (an off-order
            // one from a work buffer; padding intact); `n <= 2` may already be
            // in Schur form
            let mut a_mut = make_case(&data, case, n, n, &device);
            let snapshot = a_mut.raw().clone();
            let buf_ptr = a_mut.raw().as_ptr();
            let a_ref: TensorReference<'_, _, DeviceBLAS, Ix2> = a_mut.view_mut().into();
            let (t_buf, w, vs) = driver::default().a(a_ref).build().unwrap().run().unwrap();
            assert!(std::ptr::eq(t_buf.view().raw().as_ptr(), buf_ptr), "{what}: buffer identity");
            let (t, z) = (t_buf.into_owned(), vs.unwrap().into_owned());
            assert_same_factors(&t0, &z0, w0.raw(), &t, &z, w.raw(), &what);
            relations(&a, &t, &z, &what);
            if n >= 3 {
                assert_destroyed_in_place(&what, &snapshot, &a_mut);
            }
        }
    }
    device.set_default_order(prev_order);
}

#[test]
fn test_gees_zero_size() {
    let device = DeviceBLAS::default();
    let a: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>();
    let (t_buf, w, vs) = DGEES::default().a(a.view()).build().unwrap().run().unwrap();
    assert_eq!(t_buf.view().shape(), &[0, 0]);
    assert_eq!(w.shape(), &[0]);
    assert_eq!(vs.unwrap().shape(), &[0, 0]);
    let (t_buf, w, vs) = DGEES::default().a(a.view()).vectors(false).build().unwrap().run().unwrap();
    assert_eq!(t_buf.view().shape(), &[0, 0]);
    assert_eq!(w.shape(), &[0]);
    assert!(vs.is_none());
    let a: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>();
    let (t_buf, w, vs) = ZGEES::default().a(a.view()).build().unwrap().run().unwrap();
    assert_eq!(t_buf.view().shape(), &[0, 0]);
    assert_eq!(w.shape(), &[0]);
    assert_eq!(vs.unwrap().shape(), &[0, 0]);
}

#[test]
fn test_gees_rejects_non_square() {
    let device = DeviceBLAS::default();
    let a: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([3usize, 4], &device)).into_dim::<Ix2>();
    let err = match DGEES::default().a(a.view()).build().unwrap().run() {
        Err(err) => err,
        Ok(_) => panic!("non-square input must fail"),
    };
    assert!(format!("{err}").contains("square"), "error: {err}");
}
