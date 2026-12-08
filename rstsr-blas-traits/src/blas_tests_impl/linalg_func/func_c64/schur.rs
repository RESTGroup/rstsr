use super::*;
use num::Complex;
use rstsr::prelude::linalg::SchurResult;

fn sorted_abs_fp(w: &[c64]) -> f64 {
    let mut abs_w: Vec<f64> = w.iter().map(|x| x.norm()).collect();
    abs_w.sort_by(|a, b| a.partial_cmp(b).unwrap());
    fingerprint(&rt::asarray((abs_w, &DeviceBLAS::default())))
}

/// `fp(sort re w)` and `fp(sort im w)` of the complex spectrum (build-portable).
fn sorted_re_im_fp(w: &[c64]) -> (f64, f64) {
    let mut re: Vec<f64> = w.iter().map(|x| x.re).collect();
    re.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut im: Vec<f64> = w.iter().map(|x| x.im).collect();
    im.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (fingerprint(&rt::asarray((re, &DeviceBLAS::default()))), fingerprint(&rt::asarray((im, &DeviceBLAS::default()))))
}

/// Self-validating checks for one slice: shapes, `A = Z T Zᴴ`, `Zᴴ Z = I`,
/// `T` upper triangular, the spectrum equals T's diagonal, `sdim = None`.
fn assert_schur_correct(a: &Tensor<c64, DeviceBLAS, Ix2>, at: &str) {
    let n = a.shape()[0];
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    let SchurResult { t, z, sdim } = result;
    assert_eq!(t.shape(), &[n, n], "{at}: T shape");
    assert_eq!(z.shape(), &[n, n], "{at}: Z shape");
    assert_eq!(sdim, None, "{at}: sdim");

    let mut eye = rt::zeros_f(([n, n], a.device())).unwrap().into_dim::<Ix2>().into_owned();
    for i in 0..n {
        eye[[i, i]] = c64::new(1.0, 0.0);
    }
    let unitary = rt::matmul(z.view().conj().t(), z.view());
    assert!(rt::allclose(unitary.view(), eye.view(), Some(1e-12)), "{at}: Z is not unitary");
    let recon = rt::matmul(rt::matmul(z.view(), t.view()), z.view().conj().t());
    assert!(rt::allclose(recon.view(), a.view(), Some(1e-11)), "{at}: A != Z T Zᴴ");

    // triangular: everything below the diagonal is zero
    for j in 0..n {
        for i in (j + 1)..n {
            assert_eq!(t[[i, j]], c64::new(0.0, 0.0), "{at}: T[{i}, {j}] below the diagonal");
        }
    }
}

#[test]
fn test_schur() {
    let device = DeviceBLAS::default();
    let a_vec = leading_block(&get_vec::<c64>('a'), 128, 1024);
    let a = rt::asarray((a_vec, [128, 128].c(), &device)).into_dim::<Ix2>().into_owned();

    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    let SchurResult { t, z, sdim } = result;
    assert_eq!(t.shape(), &[128, 128]);
    assert_eq!(z.shape(), &[128, 128]);
    assert_eq!(sdim, None);

    // the spectrum is the diagonal of T; sorted |w|, re w, im w are build-portable
    let diag = t.view().diag();
    let fp_w = sorted_abs_fp(diag.raw());
    assert!((fp_w - 16.678222920881478).abs() < 1e-8, "fp(sort |w|) = {fp_w:.17}");
    let (fp_re, fp_im) = sorted_re_im_fp(diag.raw());
    assert!((fp_re - 5.307330133498439).abs() < 1e-8, "fp(sort re w) = {fp_re:.17}");
    assert!((fp_im - 10.527929101732498).abs() < 1e-8, "fp(sort im w) = {fp_im:.17}");

    // the eigenvalues of the input, compared through the canonical order
    let w = rt::linalg::eigvals(a.view());
    let mut lam: Vec<(f64, f64)> = w.iter().map(|x| (x.re, x.im)).collect();
    lam.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut dia: Vec<(f64, f64)> = t.view().diag().iter().map(|&x| (x.re, x.im)).collect();
    dia.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for ((&lr, &di), k) in lam.iter().zip(dia.iter()).zip(0..) {
        assert!(Complex::new(lr.0 - di.0, lr.1 - di.1).norm() < 1e-8, "T diagonal {k} vs eigvals: {lr:?} vs {di:?}");
    }
    assert_schur_correct(&a, "schur c64 128");
}

#[test]
fn test_schur_relations() {
    let device = DeviceBLAS::default();
    let a_vec = &get_vec::<c64>('b')[..6 * 6];
    let a = rt::asarray((a_vec, [6, 6].c(), &device)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&a, "6x6");
}

#[test]
fn test_schur_layout_and_stack() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let a0 = get_vec::<c64>('b')[..5 * 5].to_vec();

    // 2-D: both orders of the input, strided view
    let a = rt::asarray((a0.clone(), [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&a, "c-contig row-major device");
    let af = rt::asarray((a0.clone(), [5, 5].f(), &device)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&af, "f-contig row-major device");
    let buf = rt::asarray((get_vec::<c64>('b')[..9 * 9].to_vec(), [9, 9].c(), &device)).into_dim::<Ix2>().into_owned();
    let strided: Tensor<c64, _, Ix2> =
        buf.i((slice!(None, None, 2), slice!(None, None, 2))).i((0..5, 0..5)).into_dim::<Ix2>().into_owned();
    assert_schur_correct(&strided, "non-contiguous");

    // batch parity against per-slice 2-D calls, both device orders
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        let batch = vec![3usize];
        let inner = [5usize, 5];
        let shape = match order {
            RowMajor => [batch.clone(), inner.to_vec()].concat(),
            ColMajor => [inner.to_vec(), batch.clone()].concat(),
        };
        let stack = rt::asarray((get_vec::<c64>('a')[75..150].to_vec(), shape.c(), &device)).into_dyn();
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
    let a0 = get_vec::<c64>('b')[..4 * 4].to_vec();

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
    let recon = rt::matmul(rt::matmul(z.view(), t.view()), z.view().conj().t());
    assert!(rt::allclose(recon.view(), snapshot.view(), Some(1e-12)), "owned input: A != Z T Zᴴ");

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
    let a: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros_f(([0usize, 0], &device)).unwrap().into_dim::<Ix2>().into_owned();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    assert_eq!(result.t.shape(), &[0, 0]);
    assert_eq!(result.z.shape(), &[0, 0]);
    // batch of empties
    let a: Tensor<c64, DeviceBLAS, _> = rt::zeros_f(([2usize, 0, 0], &device)).unwrap().into_dyn();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    assert_eq!(result.t.shape(), &[2, 0, 0]);
    // empty batch
    let a: Tensor<c64, DeviceBLAS, _> = rt::zeros_f(([0usize, 3, 3], &device)).unwrap().into_dyn();
    let result: SchurResult<_, _, Option<usize>> = rt::linalg::schur(a.view());
    assert_eq!(result.t.shape(), &[0, 3, 3]);
    assert_eq!(result.z.shape(), &[0, 3, 3]);
}

#[test]
fn test_schur_ndim_error() {
    let device = DeviceBLAS::default();
    let v = rt::asarray((get_vec::<c64>('a')[..4].to_vec(), [4usize], &device)).into_dim::<Ix1>();
    let msg = format!("{}", rt::linalg::schur_f(v.view()).err().expect("1-D a must fail"));
    assert!(msg.contains("InvalidLayout"), "1-D error message: {msg}");
    let a = rt::asarray((get_vec::<c64>('a')[..12].to_vec(), [3usize, 4].c(), &device)).into_dim::<Ix2>().into_owned();
    let msg = format!("{}", rt::linalg::schur_f(a.view()).err().expect("non-square a must fail"));
    assert!(msg.contains("InvalidLayout") && msg.contains("square"), "non-square error message: {msg}");
}
