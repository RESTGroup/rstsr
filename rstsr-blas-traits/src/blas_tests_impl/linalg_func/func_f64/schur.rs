use super::*;
use num::Complex;
use rstsr::prelude::linalg::SchurResult;

/// The spectrum read from the quasi-triangular real Schur form `T` (1x1
/// blocks and standardized 2x2 blocks `[a b; c a]`, `b·c < 0`).
fn spectrum_from_real_t(t: &Tensor<f64, DeviceBLAS, Ix2>) -> Vec<Complex<f64>> {
    let n = t.shape()[0];
    let mut w = Vec::new();
    let mut j = 0;
    while j < n {
        let a = t[[j, j]];
        if j == n - 1 || t[[j + 1, j]] == 0.0 {
            w.push(Complex::new(a, 0.0));
            j += 1;
        } else {
            let b = t[[j, j + 1]];
            let c = t[[j + 1, j]];
            let im = (-b * c).sqrt();
            w.push(Complex::new(a, im));
            w.push(Complex::new(a, -im));
            j += 2;
        }
    }
    w
}

fn sorted_spectrum_fp(w: &[Complex<f64>]) -> (f64, f64) {
    let mut re: Vec<f64> = w.iter().map(|x| x.re).collect();
    re.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut im: Vec<f64> = w.iter().map(|x| x.im.abs()).collect();
    im.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (fingerprint(&rt::asarray((re, &DeviceBLAS::default()))), fingerprint(&rt::asarray((im, &DeviceBLAS::default()))))
}

/// Self-validating checks for one slice: shapes, `A = Z T Zᵀ`, `Zᵀ Z = I`,
/// `T` quasi-triangular with standardized 2x2 blocks, `sdim = None`.
fn assert_schur_correct(a: &Tensor<f64, DeviceBLAS, Ix2>, at: &str) {
    let n = a.shape()[0];
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    let SchurResult { t, z, sdim } = result;
    assert_eq!(t.shape(), &[n, n], "{at}: T shape");
    assert_eq!(z.shape(), &[n, n], "{at}: Z shape");
    assert_eq!(sdim, None, "{at}: sdim");

    let eye: Tensor<f64, DeviceBLAS, Ix2> = rt::eye_f((n, a.device())).unwrap().into_dim::<Ix2>().into_owned();
    let unitary = rt::matmul(z.view(), z.view().t());
    assert!(rt::allclose(unitary.view(), eye.view(), Some(1e-12)), "{at}: Z is not orthogonal");
    let recon = rt::matmul(rt::matmul(z.view(), t.view()), z.view().t());
    assert!(rt::allclose(recon.view(), a.view(), Some(1e-11)), "{at}: A != Z T Zᵀ");

    // quasi-triangular: everything below the first sub-diagonal is zero
    for j in 0..n {
        for i in (j + 2)..n {
            assert_eq!(t[[i, j]], 0.0, "{at}: T[{i}, {j}] below the sub-diagonal");
        }
    }
    // the 2x2 blocks are standardized: equal diagonal entries, b·c < 0
    let mut j = 0;
    while j < n {
        if j == n - 1 || t[[j + 1, j]] == 0.0 {
            j += 1;
        } else {
            assert!(
                (t[[j, j]] - t[[j + 1, j + 1]]).abs() < 1e-10 && t[[j, j + 1]] * t[[j + 1, j]] < 0.0,
                "{at}: block at {j} is not standardized"
            );
            j += 2;
        }
    }
}

#[test]
fn test_schur() {
    let device = DeviceBLAS::default();
    let a_vec = leading_block(&get_vec::<f64>('a'), 128, 1024);
    let a = rt::asarray((a_vec, [128, 128].c(), &device)).into_dim::<Ix2>().into_owned();

    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    let SchurResult { t, z, sdim } = result;
    assert_eq!(t.shape(), &[128, 128]);
    assert_eq!(z.shape(), &[128, 128]);
    assert_eq!(sdim, None);

    // the spectrum read from T (build-portable); the factors are not
    let w = spectrum_from_real_t(&t);
    let (fp_re, fp_im) = sorted_spectrum_fp(&w);
    assert!((fp_re - 6.778490790868409).abs() < 1e-8, "fp(re w) = {fp_re:.17}");
    assert!((fp_im - 11.875732647594008).abs() < 1e-8, "fp(|im w|) = {fp_im:.17}");
    assert_schur_correct(&a, "schur f64 128");

    // the SciPy docstring 3x3 example: the factors themselves (portable)
    let a3 = rt::asarray((vec![0.0, 2.0, 2.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a3.view());
    let fp_t: f64 = fingerprint(&result.t);
    assert!((fp_t - 5.3445529165032655).abs() < 1e-8, "fp(T) docstring");
    let fp_z: f64 = fingerprint(&result.z);
    assert!((fp_z - -0.11951807934842779).abs() < 1e-8, "fp(Z) docstring");
    // destructures as (t, z); sdim dropped
    let (t, z): (Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>) = result.into();
    assert_eq!(t.shape(), &[3, 3]);
    assert_eq!(z.shape(), &[3, 3]);
    assert!(rt::allclose(rt::matmul(rt::matmul(z.view(), t.view()), z.view().t()).view(), a3.view(), Some(1e-14)));
}

#[test]
fn test_schur_relations() {
    let device = DeviceBLAS::default();
    // a small matrix that exercises a 2x2 block (complex conjugate pair)
    let a = rt::asarray((vec![1.0, 2.0, -2.0, 1.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    let t = &result.t;
    let w = spectrum_from_real_t(t);
    assert!(w[0].im.abs() > 1.9 && (w[1] == w[0].conj()), "the pair was not read from T: {w:?}");
    assert_schur_correct(&a, "2x2 pair");

    // a larger random matrix
    let a_vec = &get_vec::<f64>('b')[..12 * 12];
    let a = rt::asarray((a_vec, [12, 12].c(), &device)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&a, "12x12");
}

#[test]
fn test_schur_layout_and_stack() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let a0 = get_vec::<f64>('b')[..5 * 5].to_vec();

    // 2-D: both orders of the input, strided view
    let a = rt::asarray((a0.clone(), [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&a, "c-contig row-major device");
    let af = rt::asarray((a0.clone(), [5, 5].f(), &device)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&af, "f-contig row-major device");
    let buf = rt::asarray((get_vec::<f64>('b')[..9 * 9].to_vec(), [9, 9].c(), &device)).into_dim::<Ix2>().into_owned();
    let strided: Tensor<f64, _, Ix2> =
        buf.i((slice!(None, None, 2), slice!(None, None, 2))).i((0..5, 0..5)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&strided, "non-contiguous");

    // batch parity: per-slice results equal the stacked call, both device orders
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        let batch = vec![3usize];
        let inner = [5usize, 5];
        let shape = match order {
            RowMajor => [batch.clone(), inner.to_vec()].concat(),
            ColMajor => [inner.to_vec(), batch.clone()].concat(),
        };
        let stack = rt::asarray((get_vec::<f64>('a')[75..150].to_vec(), shape.c(), &device)).into_dyn();
        let stacked_res: SchurResult<_, _, Option<usize>> = rt::linalg::schur(stack.view());
        assert_eq!(stacked_res.t.shape(), stack.shape(), "batch shape ({order:?})");
        for i in 0..3 {
            let slice = match order {
                RowMajor => stack.i((i, .., ..)).into_dim::<Ix2>(),
                ColMajor => stack.i((.., .., i)).into_dim::<Ix2>(),
            };
            let single: SchurResult<_, _, Option<usize>> = rt::linalg::schur(slice.view());
            let t_view = stacked_res.t.view();
            let t_slice = match order {
                RowMajor => t_view.i((i, .., ..)),
                ColMajor => t_view.i((.., .., i)),
            };
            assert!(
                rt::allclose(t_slice.into_dim::<Ix2>().view(), single.t.view(), Some(1e-13)),
                "t slice {i} ({order:?})"
            );
            let z_view = stacked_res.z.view();
            let z_slice = match order {
                RowMajor => z_view.i((i, .., ..)),
                ColMajor => z_view.i((.., .., i)),
            };
            assert!(
                rt::allclose(z_slice.into_dim::<Ix2>().view(), single.z.view(), Some(1e-13)),
                "z slice {i} ({order:?})"
            );
        }
    }
}

#[test]
fn test_schur_owned_inputs() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let a0 = get_vec::<f64>('b')[..4 * 4].to_vec();

    // an owned / mutable input in the device order is consumed and destroyed
    let mut a = rt::asarray((a0.clone(), [4, 4], &device)).into_dim::<Ix2>().into_owned();
    let snapshot = a.clone();
    let _ = rt::linalg::schur(a.view_mut());
    assert!(!rt::allclose(a.view(), snapshot.view(), None), "an in-order TensorMut input must be destroyed");

    // an owned input is consumed (SciPy overwrite_a = True)
    let a = rt::asarray((a0.clone(), [4, 4], &device)).into_dim::<Ix2>().into_owned();
    let snapshot = a.clone();
    let SchurResult { t, z, sdim } = rt::linalg::schur(a);
    assert_eq!(sdim, None);
    let recon = rt::matmul(rt::matmul(z.view(), t.view()), z.view().t());
    assert!(rt::allclose(recon.view(), snapshot.view(), Some(1e-12)), "owned input: A != Z T Zᵀ");

    // a shared reference is only read (SciPy overwrite_a = False)
    let a = rt::asarray((a0.clone(), [4, 4], &device)).into_dim::<Ix2>().into_owned();
    let snapshot = a.clone();
    let _ = rt::linalg::schur(&a);
    assert!(rt::allclose(a.view(), snapshot.view(), None), "a &TensorAny input must be untouched");

    // a view (SciPy overwrite_a = False) is never written through
    let a = rt::asarray((a0.clone(), [4, 4], &device)).into_dim::<Ix2>().into_owned();
    let snapshot = a.clone();
    let _ = rt::linalg::schur(a.view());
    assert!(rt::allclose(a.view(), snapshot.view(), None), "a view input must be untouched");

    // an off-order mutable input is only read
    let mut a = rt::asarray((a0.clone(), [4, 4].f(), &device)).into_dim::<Ix2>().into_owned();
    let snapshot = a.clone();
    let _ = rt::linalg::schur(a.view_mut());
    assert!(rt::allclose(a.view(), snapshot.view(), None), "an off-order mutable input must be untouched");
}

#[test]
fn test_schur_zero_size() {
    let device = DeviceBLAS::default();
    let a: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros_f(([0usize, 0], &device)).unwrap().into_dim::<Ix2>().into_owned();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    assert_eq!(result.t.shape(), &[0, 0]);
    assert_eq!(result.z.shape(), &[0, 0]);
    // batch of empties
    let a: Tensor<f64, DeviceBLAS, _> = rt::zeros_f(([2usize, 0, 0], &device)).unwrap().into_dyn();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    assert_eq!(result.t.shape(), &[2, 0, 0]);
    // empty batch
    let a: Tensor<f64, DeviceBLAS, _> = rt::zeros_f(([0usize, 3, 3], &device)).unwrap().into_dyn();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    assert_eq!(result.t.shape(), &[0, 3, 3]);
    assert_eq!(result.z.shape(), &[0, 3, 3]);
}

#[test]
fn test_schur_ndim_error() {
    let device = DeviceBLAS::default();
    let v = rt::asarray((get_vec::<f64>('a')[..4].to_vec(), [4usize], &device)).into_dim::<Ix1>();
    let msg = format!("{}", rt::linalg::schur_f(v.view()).err().expect("1-D a must fail"));
    assert!(msg.contains("InvalidLayout"), "1-D error message: {msg}");
    let a = rt::asarray((get_vec::<f64>('a')[..12].to_vec(), [3usize, 4].c(), &device)).into_dim::<Ix2>().into_owned();
    let msg = format!("{}", rt::linalg::schur_f(a.view()).err().expect("non-square a must fail"));
    assert!(msg.contains("InvalidLayout") && msg.contains("square"), "non-square error message: {msg}");
}
