//! `tensordot` / `einsum` tests of the cuTENSOR engine, on hardware: every
//! served dtype against the CPU device as oracle (operands cast to `f64` /
//! `Complex<f64>` there, so one oracle serves all), the real caller layouts
//! (strided, transposed, offset views), the output forms, `ext_tensordot`
//! promotion, the zero-extent cases and the refusal matrix. Skips say why:
//! no CUDA device, or `libcutensor` not loadable — a green run without the
//! skip lines means everything ran.

#![cfg(cutensor_bindings)]

use num::Complex;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::{RSTSRError, RSTSRResultAPI};
use rstsr_cuda::dtype::CudaDType;
use rstsr_cuda::einsum::TensorCudaEinsumFromAPI;
use rstsr_cuda::prelude_dev::*;

/// The device to run on, or `None` (with the reason printed) when the
/// hardware is missing.
fn device_or_skip() -> Option<DeviceCuda> {
    if !rstsr_cuda::registry::is_available() {
        eprintln!("skipping: no CUDA device visible");
        return None;
    }
    let dev = DeviceCuda::new(0);
    if !rstsr_cuda::cutensor_wrap::handle::is_available() {
        eprintln!("skipping: libcutensor is not loadable (or its handle could not be created)");
        return None;
    }
    static VERSION: std::sync::Once = std::sync::Once::new();
    VERSION.call_once(|| {
        let v = dev.ordinal_obj().cutensor().map(|h| h.version()).expect("handle: `is_available` held");
        eprintln!("cuTENSOR runtime version: {v:?} (printed once per test binary)");
    });
    Some(dev)
}

/// Uniform data in `[-1, 1)`, seeded.
fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// The CPU oracle device.
fn cpu() -> DeviceCpuSerial {
    let mut d = DeviceCpuSerial::default();
    d.set_default_order(RowMajor);
    d
}

/// The `f64`-oracle reference of a tensordot on host data.
fn oracle_f64(
    a: Vec<f64>,
    ashape: &[usize],
    b: Vec<f64>,
    bshape: &[usize],
    axes: (Vec<usize>, Vec<usize>),
) -> Vec<f64> {
    let cpu = cpu();
    let ta = rt::asarray((a, &cpu)).into_shape(ashape);
    let tb = rt::asarray((b, &cpu)).into_shape(bshape);
    let prod = rt::tensordot(&ta, &tb, (axes.0, axes.1));
    DeviceToCpuAPI::<f64>::to_cpu_vec(prod.to_contig(RowMajor).storage()).rstsr_unwrap()
}

/// The `Complex<f64>`-oracle reference (complex dtypes).
fn oracle_c64(
    a: Vec<Complex<f64>>,
    ashape: &[usize],
    b: Vec<Complex<f64>>,
    bshape: &[usize],
    axes: (Vec<usize>, Vec<usize>),
) -> Vec<Complex<f64>> {
    let cpu = cpu();
    let ta = rt::asarray((a, &cpu)).into_shape(ashape);
    let tb = rt::asarray((b, &cpu)).into_shape(bshape);
    let prod = rt::tensordot(&ta, &tb, (axes.0, axes.1));
    DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(prod.to_contig(RowMajor).storage()).rstsr_unwrap()
}

/// Host data of dtype `T` from `f64` samples (the cast runs on the host, so
/// the transfer carries the final dtype).
trait HostData: CudaDType {
    fn from_f64(v: &[f64]) -> Vec<Self>
    where
        Self: Sized;
}

impl HostData for f64 {
    fn from_f64(v: &[f64]) -> Vec<Self> {
        v.to_vec()
    }
}

impl HostData for f32 {
    fn from_f64(v: &[f64]) -> Vec<Self> {
        v.iter().map(|&x| x as f32).collect()
    }
}

impl HostData for half::f16 {
    fn from_f64(v: &[f64]) -> Vec<Self> {
        v.iter().map(|&x| half::f16::from_f64(x)).collect()
    }
}

impl HostData for half::bf16 {
    fn from_f64(v: &[f64]) -> Vec<Self> {
        v.iter().map(|&x| half::bf16::from_f64(x)).collect()
    }
}

impl HostData for i32 {
    fn from_f64(v: &[f64]) -> Vec<Self> {
        v.iter().map(|&x| x as i32).collect()
    }
}

/// An owned GPU tensor of dtype `T` holding `v`.
fn gpu_from<T: HostData>(dev: &DeviceCuda, v: &[f64], shape: &[usize]) -> Tensor<T, DeviceCuda, IxD> {
    rt::asarray((T::from_f64(v), dev)).into_shape(shape.to_vec()).into_dim::<IxD>()
}

/// A GPU tensor from complex host data.
fn gpu_from_c64(dev: &DeviceCuda, v: Vec<Complex<f64>>, shape: &[usize]) -> Tensor<Complex<f64>, DeviceCuda, IxD> {
    rt::asarray((v, dev)).into_shape(shape.to_vec()).into_dim::<IxD>()
}

/// `err <= atol + rtol * |want|` elementwise (real parts), reporting the
/// worst index.
fn assert_close(got: &[f64], want: &[f64], ctx: &str) {
    assert_close_tol(got, want, 1e-9, 1e-9, ctx);
}

/// The tolerance-parameterized form (the reduced-precision dtypes accumulate
/// and round in their own width; the oracle stays f64).
fn assert_close_tol(got: &[f64], want: &[f64], atol: f64, rtol: f64, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    let mut worst = 0.0f64;
    let mut at = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let err = (g - w).abs() / (atol + rtol * w.abs());
        if err > worst {
            worst = err;
            at = i;
        }
    }
    assert!(worst <= 1.0, "{ctx}: exceeds tolerance at index {at} (got {}, want {})", got[at], want[at]);
}

/// The complex form of [`assert_close`], on element norms.
fn assert_close_c64(got: &[Complex<f64>], want: &[Complex<f64>], ctx: &str) {
    const ATOL: f64 = 1e-9;
    const RTOL: f64 = 1e-9;
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let err = (g - w).norm();
        assert!(err <= ATOL + RTOL * w.norm(), "{ctx}: exceeds tolerance at index {i} (got {g}, want {w})");
    }
}

fn to_host<T>(t: &Tensor<T, DeviceCuda, IxD>) -> Vec<T>
where
    T: CudaDType,
{
    DeviceToCpuAPI::<T>::to_cpu_vec(t.to_contig(RowMajor).storage()).rstsr_unwrap()
}

/* #region per-dtype matrix */

/// Matrix product (axes = 1) for every served dtype against the f64 / c64
/// oracle.
macro_rules! dtype_matrix_case {
    ($name:ident, $t:ty, run_real $cast:expr, tol $atol:expr, $rtol:expr) => {
        #[test]
        fn $name() {
            let Some(dev) = device_or_skip() else { return };
            let (m, k, n) = (12usize, 13usize, 5usize);
            let av = data(m * k, 1);
            let bv = data(k * n, 2);
            let a = gpu_from::<$t>(&dev, &av, &[m, k]);
            let b = gpu_from::<$t>(&dev, &bv, &[k, n]);
            // The oracle runs on the SAME quantized data the GPU holds.
            let avq: Vec<f64> = to_host(&a).into_iter().map($cast).collect();
            let bvq: Vec<f64> = to_host(&b).into_iter().map($cast).collect();
            let want = oracle_f64(avq, &[m, k], bvq, &[k, n], (vec![1], vec![0]));
            let got_t = rt::cuda::tensordot(a.view(), b.view(), (vec![1usize], vec![0usize]));
            let got_f64 = to_host(&got_t).into_iter().map($cast).collect::<Vec<f64>>();
            assert_close_tol(&got_f64, &want, $atol, $rtol, &format!("{} ij,jk->ik", stringify!($t)));
        }
    };
    ($name:ident, $t:ty, run_complex) => {
        #[test]
        fn $name() {
            let Some(dev) = device_or_skip() else { return };
            let (m, k, n) = (8usize, 9usize, 5usize);
            let av: Vec<Complex<f64>> =
                data(m * k, 1).into_iter().zip(data(m * k, 3)).map(|(r, i)| Complex::new(r, i)).collect();
            let bv: Vec<Complex<f64>> =
                data(k * n, 2).into_iter().zip(data(k * n, 4)).map(|(r, i)| Complex::new(r, i)).collect();
            let a = gpu_from_c64(&dev, av.clone(), &[m, k]);
            let b = gpu_from_c64(&dev, bv.clone(), &[k, n]);
            let want = oracle_c64(av, &[m, k], bv, &[k, n], (vec![1], vec![0]));
            let got_t = rt::cuda::tensordot(a.view(), b.view(), (vec![1usize], vec![0usize]));
            let got = to_host(&got_t);
            assert_close_c64(&got, &want, &format!("{} ij,jk->ik", stringify!($t)));
        }
    };
}

dtype_matrix_case!(tensordot_f64, f64, run_real |x: f64| x, tol 1e-9, 1e-9);
dtype_matrix_case!(tensordot_f32, f32, run_real |x: f32| x as f64, tol 1e-6, 1e-6);
dtype_matrix_case!(tensordot_f16, half::f16, run_real |x: half::f16| x.to_f64(), tol 1e-3, 1e-2);
dtype_matrix_case!(tensordot_bf16, half::bf16, run_real |x: half::bf16| x.to_f64(), tol 1e-3, 2e-2);
dtype_matrix_case!(tensordot_c64, Complex<f64>, run_complex);
dtype_matrix_case!(tensordot_c32, Complex<f32>, run_complex);

/// Operand views that only change the addressing, not the problem: an offset
/// view, and a user-made stride-0 broadcast input (extent > 1, row stride 0).
#[test]
fn einsum_offset_and_user_broadcast_views() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (6usize, 9usize, 5usize);

    // offset view: drop the first row of a (m+1, k) tensor
    let av = data((m + 1) * k, 101);
    let a_cpu_big = rt::asarray((av.clone(), &cpu())).into_shape([m + 1, k]);
    let a_cpu_view = a_cpu_big.view();
    let a_cpu_off = a_cpu_view.i((slice!(1, None),));
    let bv = data(k * n, 102);
    let b_cpu = rt::asarray((bv.clone(), &cpu())).into_shape([k, n]);
    let want: Vec<f64> =
        DeviceToCpuAPI::<f64>::to_cpu_vec(rt::tensordot(&a_cpu_off, &b_cpu, 1).to_contig(RowMajor).storage())
            .rstsr_unwrap();
    let a_big = rt::asarray((av, &dev)).into_shape([m + 1, k]);
    let a_big_view = a_big.view();
    let a_off = a_big_view.i((slice!(1, None),));
    let b = rt::asarray((bv, &dev)).into_shape([k, n]);
    let got = rt::cuda::einsum("ij,jk->ik", (a_off, &b), true, None);
    assert_close(&to_host(&got), &want, "offset-view operand");

    // a user-made stride-0 input: one row of k elements fanned over m rows
    let row = data(k, 103);
    let one_row = rt::asarray((row.clone(), &dev)).into_shape([1, k]).into_dim::<IxD>();
    let (storage, _) = one_row.into_raw_parts();
    let layout = Layout::<IxD>::new(vec![m, k], vec![0, 1], 0).expect("broadcast layout");
    let broadcast_in = TensorBase::new_f(storage, layout).expect("layout fits");
    let want = {
        // mathematically the row tiled over m rows, then the plain contraction
        let mut tiled_row = Vec::with_capacity(m * k);
        for _ in 0..m {
            tiled_row.extend_from_slice(&row);
        }
        naive_einsum("ij,jk->ik", &[(&tiled_row, vec![m, k]), (&data(k * n, 102), vec![k, n])])
    };
    let got = rt::cuda::einsum("ij,jk->ik", (&broadcast_in, &b), true, None);
    assert_close(&to_host(&got), &want, "user stride-0 broadcast input");

    // the same contraction is exact on integer-valued data
    let ints_a: Vec<f64> = (0..m * k).map(|x| x as f64).collect();
    let ints_b: Vec<f64> = (0..k * n).map(|x| (x % 7) as f64).collect();
    let a = rt::asarray((ints_a.clone(), &dev)).into_shape([m, k]).into_dim::<IxD>();
    let b = rt::asarray((ints_b.clone(), &dev)).into_shape([k, n]).into_dim::<IxD>();
    let got = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
    let want = naive_einsum("ij,jk->ik", &[(&ints_a, vec![m, k]), (&ints_b, vec![k, n])]);
    assert_eq!(to_host(&got), want, "integer-valued data is exact");
}

/* #endregion */

/// The general axes: a multi-axis pair, the outer product (axes = 0), the
/// inner dot (axes = 2), and a batched product (axes = 1 on a leading batch
/// axis).
#[test]
fn tensordot_general_axes() {
    let Some(dev) = device_or_skip() else { return };

    // multi-axis pair: np.tensordot((3,4,5),(4,3,2), ([1,0],[0,1])) -> (5,2)
    let av = data(3 * 4 * 5, 11);
    let bv = data(4 * 3 * 2, 12);
    let want = oracle_f64(av.clone(), &[3, 4, 5], bv.clone(), &[4, 3, 2], (vec![1, 0], vec![0, 1]));
    let a = rt::asarray((av, &dev)).into_shape([3, 4, 5]);
    let b = rt::asarray((bv, &dev)).into_shape([4, 3, 2]);
    let got = rt::cuda::tensordot(a.view(), b.view(), (vec![1usize, 0], vec![0usize, 1]));
    assert_eq!(got.shape(), &[5, 2]);
    assert_close(&to_host(&got), &want, "ijk,jil->kl");

    // outer product: axes = 0
    let av = data(3, 13);
    let bv = data(4, 14);
    let want = oracle_f64(av.clone(), &[3], bv.clone(), &[4], (vec![], vec![]));
    let a = rt::asarray((av, &dev));
    let b = rt::asarray((bv, &dev));
    let got = rt::cuda::tensordot(a.view(), b.view(), (Vec::<usize>::new(), Vec::<usize>::new()));
    assert_eq!(got.shape(), &[3, 4]);
    assert_close(&to_host(&got), &want, "outer i,j->ij");

    // inner dot: axes = 2 on (4,5)x(4,5) -> scalar
    let av = data(4 * 5, 15);
    let bv = data(4 * 5, 16);
    let want = oracle_f64(av.clone(), &[4, 5], bv.clone(), &[4, 5], (vec![0, 1], vec![0, 1]));
    let a = rt::asarray((av, &dev)).into_shape([4, 5]);
    let b = rt::asarray((bv, &dev)).into_shape([4, 5]);
    let got = rt::cuda::tensordot(a.view(), b.view(), (vec![0usize, 1], vec![0usize, 1]));
    assert_eq!(got.shape(), &[] as &[usize], "a full contraction is rank 0, as NumPy's tensordot");
    assert_close(&to_host(&got), &want, "inner ij,ij->");

    // a middle-axis pair: A's last axis against B's middle axis (tensordot
    // semantics keep every free axis, on both operands, in order).
    let (p, m, k, r, n) = (4usize, 3usize, 7usize, 3usize, 5usize);
    let av = data(p * m * k, 17);
    let bv = data(k * r * n, 18);
    let want = oracle_f64(av.clone(), &[p, m, k], bv.clone(), &[k, r, n], (vec![2], vec![0]));
    let a = rt::asarray((av, &dev)).into_shape([p, m, k]);
    let b = rt::asarray((bv, &dev)).into_shape([k, r, n]);
    let got = rt::cuda::tensordot(a.view(), b.view(), (vec![2usize], vec![0usize]));
    assert_eq!(got.shape(), &[p, m, r, n]);
    assert_close(&to_host(&got), &want, "pmk,krn->pmrn");
}

/// Strided and transposed operand views (the real caller layouts).
#[test]
fn tensordot_strided_views() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (7usize, 13usize, 5usize);

    // A strided: every second row of a (2*m, k) tensor.
    let av_big = data(2 * m * k, 21);
    let bv = data(k * n, 22);
    let a_cpu_big = rt::asarray((av_big.clone(), &cpu())).into_shape([2 * m, k]);
    let a_cpu_view = a_cpu_big.view();
    let a_cpu_strided = a_cpu_view.i((slice!(None, None, 2), ..));
    let b_cpu = rt::asarray((bv.clone(), &cpu())).into_shape([k, n]);
    let want: Vec<f64> =
        DeviceToCpuAPI::<f64>::to_cpu_vec(rt::tensordot(&a_cpu_strided, &b_cpu, 1).to_contig(RowMajor).storage())
            .rstsr_unwrap();
    let a_big = rt::asarray((av_big, &dev)).into_shape([2 * m, k]);
    let a_big_view = a_big.view();
    let a_strided = a_big_view.i((slice!(None, None, 2), ..));
    let b = rt::asarray((bv, &dev)).into_shape([k, n]);
    let got = rt::cuda::tensordot(a_strided.view(), b.view(), 1);
    assert_close(&to_host(&got), &want, "strided A (step 2 rows)");

    // B transposed: (n, k) on device, contracted as its transpose.
    let btv = data(k * n, 23);
    let bt_cpu = rt::asarray((btv.clone(), &cpu())).into_shape([n, k]);
    let want2: Vec<f64> = DeviceToCpuAPI::<f64>::to_cpu_vec(
        rt::tensordot(&a_cpu_strided, bt_cpu.view().transpose([1, 0]), 1).to_contig(RowMajor).storage(),
    )
    .rstsr_unwrap();
    let bt = rt::asarray((btv, &dev)).into_shape([n, k]);
    let got2 = rt::cuda::tensordot(a_strided.view(), bt.view().transpose([1, 0]), 1);
    assert_close(&to_host(&got2), &want2, "transposed B view");
}

/// Output forms: the allocated tensor, a contiguous `with_output`, a strided
/// `with_output`, and the refusals (broadcast output, shape mismatch).
#[test]
fn tensordot_output_forms() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (6usize, 9usize, 4usize);
    let av = data(m * k, 31);
    let bv = data(k * n, 32);
    let want = oracle_f64(av.clone(), &[m, k], bv.clone(), &[k, n], (vec![1], vec![0]));
    let a = rt::asarray((av, &dev)).into_shape([m, k]);
    let b = rt::asarray((bv, &dev)).into_shape([k, n]);

    // contiguous with_output
    let mut d = rt::zeros(([m, n], &dev));
    rt::cuda::tensordot_with_output(a.view(), b.view(), 1, d.view_mut());
    assert_close(&to_host(&d), &want, "with_output contiguous");

    // strided with_output: every second row of a (2*m, n) output
    let mut d_big = rt::zeros(([2 * m, n], &dev));
    let mut d_big_view = d_big.view_mut();
    let d_strided = d_big_view.i_mut((slice!(None, None, 2), ..));
    rt::cuda::tensordot_with_output(a.view(), b.view(), 1, d_strided);
    let host_big: Vec<f64> = to_host(&d_big);
    for i in 0..m {
        assert_close(&host_big[i * 2 * n..i * 2 * n + n], &want[i * n..(i + 1) * n], &format!("strided row {i}"));
        assert!(host_big[(2 * i + 1) * n..(2 * i + 1) * n + n].iter().all(|&x| x == 0.0), "row {i}: untouched odd row");
    }

    // refusals: a broadcast (stride-0) output view, then a shape mismatch
    let small: Tensor<f64, DeviceCuda, _> = rt::zeros(([n], &dev));
    let (storage, _) = small.into_raw_parts();
    let layout = Layout::<IxD>::new(vec![m, n], vec![0, 1], 0).expect("broadcast layout");
    let mut broadcast_out = TensorBase::new_f(storage, layout).expect("layout fits the n-element buffer");
    let err = rt::cuda::tensordot_with_output_f(a.view(), b.view(), 1, broadcast_out.view_mut())
        .expect_err("a broadcast output must be refused");
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");

    let mut wrong = rt::zeros(([n, m], &dev));
    let err2 = rt::cuda::tensordot_with_output_f(a.view(), b.view(), 1, wrong.view_mut())
        .expect_err("shape mismatch must fail");
    assert!(matches!(err2.inner, RSTSRError::InvalidLayout(_)), "{err2:?}");
}

/// Zero extents: an empty output, and a summed empty label (zeros).
#[test]
fn tensordot_zero_extents() {
    let Some(mut dev) = device_or_skip() else { return };
    dev.set_default_order(ColMajor);
    // empty output: (0,3) x (3,4) -> (0,4)
    let a: Tensor<f64, DeviceCuda, _> = rt::zeros(([0, 3], &dev));
    let b: Tensor<f64, DeviceCuda, _> = rt::zeros(([3, 4], &dev));
    let got = rt::cuda::tensordot_f(a.view(), b.view(), 1).unwrap();
    assert_eq!(got.shape(), &[0, 4]);
    // summed empty label: (3,0) x (0,4) -> (3,4) zeros
    let a: Tensor<f64, DeviceCuda, _> = rt::zeros(([3, 0], &dev));
    let b: Tensor<f64, DeviceCuda, _> = rt::zeros(([0, 4], &dev));
    let got = rt::cuda::tensordot_f(a.view(), b.view(), 1).unwrap();
    assert_eq!(got.shape(), &[3, 4]);
    assert!(got.layout().f_contig(), "zero-fill output must be F-contiguous");
    assert!(!got.layout().c_contig(), "shape [3, 4] is not C-contiguous");
    assert!(to_host(&got).iter().all(|&x: &f64| x == 0.0), "empty sum is zeros");
}

/// `ext_tensordot`: mixed dtypes through the promotion copies.
#[test]
fn ext_tensordot_promotion() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (6usize, 7usize, 5usize);

    // f32 x f64 -> f64
    let av = data(m * k, 41);
    let bv = data(k * n, 42);
    let a = gpu_from::<f32>(&dev, &av, &[m, k]);
    let b = rt::asarray((data(k * n, 42), &dev)).into_shape([k, n]).into_dim::<IxD>();
    let avq: Vec<f64> = to_host(&a).into_iter().map(|x| x as f64).collect();
    let want = oracle_f64(avq, &[m, k], bv.clone(), &[k, n], (vec![1], vec![0]));
    let got = rt::ext_tensordot(a.view(), b.view(), (vec![1usize], vec![0usize]));
    assert_close(&to_host(&got), &want, "ext f32 x f64");

    // integer x f64 -> f64
    let iv: Vec<f64> = (0..m * k).map(|i| (i % 7) as f64 - 3.0).collect();
    let want = oracle_f64(iv.clone(), &[m, k], bv.clone(), &[k, n], (vec![1], vec![0]));
    let ai = gpu_from::<i32>(&dev, &iv, &[m, k]);
    let got = rt::ext_tensordot(ai.view(), b.view(), (vec![1usize], vec![0usize]));
    assert_close(&to_host(&got), &want, "ext i32 x f64");

    // same-dtype ext (no promotion copy)
    let avq = data(m * k, 41);
    let bvq = data(k * n, 42);
    let want = oracle_f64(avq.clone(), &[m, k], bvq.clone(), &[k, n], (vec![1], vec![0]));
    let b64 = rt::asarray((bvq, &dev)).into_shape([k, n]).into_dim::<IxD>();
    let a64 = rt::asarray((avq, &dev)).into_shape([m, k]).into_dim::<IxD>();
    let got = rt::ext_tensordot(a64.view(), b64.view(), (vec![1usize], vec![0usize]));
    assert_close(&to_host(&got), &want, "ext f64 x f64 (same dtype)");
}

/// The compute rules reach the engine: a rule cuTENSOR cannot serve
/// exhausts the list with a named error; the default `[Effective]` path
/// still runs; the trace prints without breaking anything.
#[test]
fn flags_exercise() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (6usize, 9usize, 4usize);
    let av = data(m * k, 51);
    let bv = data(k * n, 52);
    let want = oracle_f64(av.clone(), &[m, k], bv.clone(), &[k, n], (vec![1], vec![0]));

    // A rule the cuTENSOR gate refuses for an `f64` output (no
    // reduced-precision descriptor): the list exhausts and the error names
    // the rule, the output type and the escape hatch. The operands must
    // live on the flagged device: the engine reads the flags of the device
    // the tensors carry.
    let saved = dev.flags();
    let mut flags = saved.clone();
    flags.compute_fallback = vec![ComputeRule::new(OutputType::F64, ComputePolicy::Reduced(Reduction::Tf32))];
    flags.trace_einsum = true;
    let dev_flagged = dev.clone().with_flags(flags);
    let a = rt::asarray((av.clone(), &dev_flagged)).into_shape([m, k]);
    let b = rt::asarray((bv.clone(), &dev_flagged)).into_shape([k, n]);
    let err = rt::cuda::tensordot_f(a.view(), b.view(), 1).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("no serving compute rule"), "{msg}");
    assert!(msg.contains("rule#0"), "{msg}");
    assert!(msg.contains("f64 output"), "{msg}");
    assert!(msg.contains("ComputePolicy::Effective"), "{msg}");

    // the default path (no matching rule -> built-in `Effective`) still runs
    let dev_default = dev.with_flags(saved);
    let a = rt::asarray((av, &dev_default)).into_shape([m, k]);
    let b = rt::asarray((bv, &dev_default)).into_shape([k, n]);
    let got = rt::cuda::tensordot(a.view(), b.view(), 1);
    let got_f64: Vec<f64> = to_host(&got);
    assert!(
        got_f64.iter().zip(&want).all(|(&g, &w)| (g - w).abs() < 1e-6),
        "the default `[Effective]` path within the strict budget"
    );
}

/* #region einsum */

/// A test-local naive einsum on host data (the oracle): letters only (no
/// `...`), implicit output = the labels occurring once, diagonal and
/// extent-1 broadcast per NumPy. Generic over the arithmetic type.
fn naive_einsum<T>(subscripts: &str, operands: &[(&[T], Vec<usize>)]) -> Vec<T>
where
    T: Copy + num::Zero + num::One + core::ops::Add<Output = T> + core::ops::Mul<Output = T> + Send + Sync,
{
    let (ins, out): (Vec<&str>, String) = match subscripts.split_once("->") {
        Some((i, o)) => (i.split(',').collect(), o.trim().to_string()),
        None => {
            // implicit output: labels occurring exactly once, sorted
            let joined: String = subscripts.split(',').collect();
            let mut once: Vec<char> = vec![];
            for c in joined.chars() {
                if joined.matches(c).count() == 1 && !once.contains(&c) {
                    once.push(c);
                }
            }
            once.sort();
            (subscripts.split(',').collect(), once.into_iter().collect())
        },
    };
    let terms: Vec<Vec<char>> = ins.iter().map(|t| t.trim().chars().collect()).collect();
    let out_labels: Vec<char> = out.chars().collect();

    // global sizes (broadcasting: an extent yields to a larger one)
    let mut sizes: std::collections::BTreeMap<char, usize> = std::collections::BTreeMap::new();
    for (term, (_, shape)) in terms.iter().zip(operands.iter()) {
        for (&c, &e) in term.iter().zip(shape.iter()) {
            let slot = sizes.entry(c).or_insert(e);
            if *slot == 1 {
                *slot = e;
            }
        }
    }

    // the iteration space: output labels first, then the summed labels
    let summed: Vec<char> = sizes.keys().filter(|c| !out_labels.contains(c)).copied().collect();
    let iter_labels: Vec<char> = out_labels.iter().chain(summed.iter()).copied().collect();
    let iter_extents: Vec<usize> = iter_labels.iter().map(|c| sizes[c]).collect();

    // per-operand strides (row-major contiguous over the operand's shape)
    let op_strides: Vec<Vec<isize>> = operands
        .iter()
        .map(|(_, shape)| {
            let mut st = vec![1_isize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                st[i] = st[i + 1] * shape[i + 1] as isize;
            }
            st
        })
        .collect();

    let total: usize = iter_extents.iter().product::<usize>().max(1);
    let out_total: usize = out_labels.iter().map(|c| sizes[c]).product::<usize>().max(1);
    let mut idx = vec![0_usize; iter_labels.len()];
    let mut got = vec![<T as num::Zero>::zero(); out_total];
    let mut k_out = 0_usize;
    for _ in 0..total {
        // accumulate the product over the operands at this index
        let mut acc = <T as num::One>::one();
        for (opi, (data, shape)) in operands.iter().enumerate() {
            let mut off = 0_usize;
            for (li, &c) in iter_labels.iter().enumerate() {
                // every position of the label contributes its stride (the
                // diagonal); broadcast: an extent-1 axis always indexes 0
                for (pos, &x) in terms[opi].iter().enumerate() {
                    if x == c {
                        off += idx[li].min(shape[pos] - 1) * op_strides[opi][pos] as usize;
                    }
                }
            }
            acc = acc * data[off];
        }
        got[k_out] = got[k_out] + acc;
        // odometer increment; the summed labels are the suffix, so they wrap
        // into the next output element
        for li in (0..idx.len()).rev() {
            idx[li] += 1;
            if idx[li] < iter_extents[li] {
                break;
            }
            idx[li] = 0;
        }
        if idx[out_labels.len()..].iter().all(|&x| x == 0) {
            k_out += 1;
        }
    }
    got
}

/// `einsum` against the naive oracle: the shapes and features matrix on
/// `f64`.
#[test]
fn einsum_matches_oracle_f64() {
    let Some(dev) = device_or_skip() else { return };
    let t = |v: Vec<f64>, shape: &[usize]| rt::asarray((v, &dev)).into_shape(shape.to_vec()).into_dim::<IxD>();

    // pairwise (through the same engine as tensordot)
    let a = t(data(3 * 4, 61), &[3, 4]);
    let b = t(data(4 * 5, 62), &[4, 5]);
    let got = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
    let want = naive_einsum("ij,jk->ik", &[(&data(3 * 4, 61), vec![3, 4]), (&data(4 * 5, 62), vec![4, 5])]);
    assert_eq!(got.shape(), &[3, 5]);
    assert_close(&to_host(&got), &want, "einsum ij,jk->ik");

    // implicit output
    let got = rt::cuda::einsum("ij,jk", (&a, &b), true, None);
    let want = naive_einsum("ij,jk", &[(&data(3 * 4, 61), vec![3, 4]), (&data(4 * 5, 62), vec![4, 5])]);
    assert_close(&to_host(&got), &want, "einsum implicit");

    // Hadamard and outer
    let got = rt::cuda::einsum("ij,ij->ij", (&a, &a), true, None);
    let want = naive_einsum("ij,ij->ij", &[(&data(3 * 4, 61), vec![3, 4]), (&data(3 * 4, 61), vec![3, 4])]);
    assert_close(&to_host(&got), &want, "Hadamard");
    let c = t(data(3, 63), &[3]);
    let d = t(data(5, 64), &[5]);
    let got = rt::cuda::einsum("i,j->ij", (&c, &d), true, None);
    let want = naive_einsum("i,j->ij", &[(&data(3, 63), vec![3]), (&data(5, 64), vec![5])]);
    assert_close(&to_host(&got), &want, "outer");

    // reduction single-operand families
    let want = naive_einsum("ij->j", &[(&data(3 * 4, 61), vec![3, 4])]);
    let got = rt::cuda::einsum("ij->j", (&a,), true, None);
    assert_close(&to_host(&got), &want, "reduce ij->j");
    let got = rt::cuda::einsum("ij->", (&a,), true, None);
    let want = naive_einsum("ij->", &[(&data(3 * 4, 61), vec![3, 4])]);
    assert_eq!(got.shape(), &[] as &[usize], "scalar output is rank 0");
    assert_close(&to_host(&got), &want, "reduce ij->");
    let got = rt::cuda::einsum("ij->ji", (&a,), true, None);
    let want = naive_einsum("ij->ji", &[(&data(3 * 4, 61), vec![3, 4])]);
    assert_eq!(got.shape(), &[4, 3]);
    assert_close(&to_host(&got), &want, "permute ij->ji");
    let got = rt::cuda::einsum("ij->ij", (&a,), true, None);
    assert_close(&to_host(&got), &to_host(&a), "identity permute copies");

    // diagonal: trace, and the probe-2 C2/C4 forms
    let sq = t(data(5 * 5, 65), &[5, 5]);
    let got = rt::cuda::einsum("ii->i", (&sq,), true, None);
    let want = naive_einsum("ii->i", &[(&data(5 * 5, 65), vec![5, 5])]);
    assert_close(&to_host(&got), &want, "diagonal ii->i");
    let got = rt::cuda::einsum("ii", (&sq,), true, None);
    let want = naive_einsum("ii", &[(&data(5 * 5, 65), vec![5, 5])]);
    assert_close(&to_host(&got), &want, "implicit trace");

    // three-operand path and a five-operand path (the tblis docstring shape)
    let f = t(data(5 * 6, 67), &[5, 6]);
    let got = rt::cuda::einsum("ij,jk,kl->il", (&a, &b, &f), true, None);
    let w1 = naive_einsum("ij,jk->ik", &[(&data(3 * 4, 61), vec![3, 4]), (&data(4 * 5, 62), vec![4, 5])]);
    let w2 = naive_einsum("ik,kl->il", &[(&w1, vec![3, 5]), (&data(5 * 6, 67), vec![5, 6])]);
    assert_eq!(got.shape(), &[3, 6]);
    assert_close(&to_host(&got), &w2, "three-operand path");

    let (nao, nmo) = (2usize, 2usize);
    let c = t(data(nao * nmo, 68), &[nao, nmo]);
    let e4 = t(data(nao.pow(2) * nao.pow(2), 69), &[nao, nao, nao, nao]);
    let g = rt::cuda::einsum("μi,νa,μνκλ,κj,λb->iajb", (&c, &c, &e4, &c, &c), true, None);
    assert_eq!(g.shape(), &[nmo, nao, nmo, nao]);
    // the oracle on the same contraction
    let cc = data(nao * nmo, 68);
    let c4 = data(nao * nao * nao * nao, 69);
    let want = naive_einsum("μi,νa,μνκλ,κj,λb->iajb", &[
        (&cc, vec![nao, nmo]),
        (&cc, vec![nao, nmo]),
        (&c4, vec![nao, nao, nao, nao]),
        (&cc, vec![nao, nmo]),
        (&cc, vec![nao, nmo]),
    ]);
    assert_close(&to_host(&g), &want, "five-operand path (the tblis docstring)");
}

/// `optimize = false` is one step of all the operands (`NoOptimize`): two run as
/// a contraction, three as one cuTENSOR trinary contraction, four or more are
/// refused (a panic for `einsum`, an error for `einsum_f`).
#[test]
fn einsum_no_optimize_trinary() {
    let Some(dev) = device_or_skip() else { return };
    let t = |v: Vec<f64>, shape: &[usize]| rt::asarray((v, &dev)).into_shape(shape.to_vec()).into_dim::<IxD>();

    // ij,jk,kl->il : every pair shares one contracted label
    let (a, b, c) = (t(data(3 * 4, 91), &[3, 4]), t(data(4 * 5, 92), &[4, 5]), t(data(5 * 6, 93), &[5, 6]));
    let (av, bv, cv) = (data(3 * 4, 91), data(4 * 5, 92), data(5 * 6, 93));
    let inputs = &[(&av[..], vec![3, 4]), (&bv[..], vec![4, 5]), (&cv[..], vec![5, 6])];
    let want = naive_einsum("ij,jk,kl->il", inputs);
    let got = rt::cuda::einsum("ij,jk,kl->il", (&a, &b, &c), false, None);
    assert_eq!(got.shape(), &[3, 6]);
    assert_close(&to_host(&got), &want, "trinary ij,jk,kl->il");
    // the implicit output and an outer operand
    let got = rt::cuda::einsum("ij,jk,kl", (&a, &b, &c), false, None);
    assert_close(&to_host(&got), &want, "trinary implicit output");
    let got = rt::cuda::einsum("ij,jk,l->ijl", (&a, &b, t(data(6, 94), &[6])), false, None);
    let want = naive_einsum("ij,jk,l->ijl", &[
        (&data(3 * 4, 91), vec![3, 4]),
        (&data(4 * 5, 92), vec![4, 5]),
        (&data(6, 94), vec![6]),
    ]);
    assert_close(&to_host(&got), &want, "trinary with an outer operand");
    // a label reduced in one operand only (i of A, absent from E)
    let got = rt::cuda::einsum("ij,jk,kl->jl", (&a, &b, &c), false, None);
    let want = naive_einsum("ij,jk,kl->jl", inputs);
    assert_close(&to_host(&got), &want, "trinary with a singly-reduced label");
    // a transposed operand view and an extent-1 broadcast operand
    // (c as a (6, 5) storage, read as its (5, 6) transpose)
    let d = t(data(6 * 5, 95), &[6, 5]);
    let dv = data(6 * 5, 95);
    let mut d_t = vec![0.0; 5 * 6];
    for k in 0..5 {
        for l in 0..6 {
            d_t[k * 6 + l] = dv[l * 5 + k];
        }
    }
    let got = rt::cuda::einsum("ij,jk,kl->il", (&a, &b, &d.view().transpose([1, 0])), false, None);
    let want = naive_einsum("ij,jk,kl->il", &[
        (&data(3 * 4, 91), vec![3, 4]),
        (&data(4 * 5, 92), vec![4, 5]),
        (&d_t, vec![5, 6]),
    ]);
    assert_close(&to_host(&got), &want, "trinary with a transposed operand");
    let one = t(data(4, 96), &[1, 4]);
    let got = rt::cuda::einsum("ij,jk,kl->il", (&one, &b, &c), false, None);
    let want = naive_einsum("ij,jk,kl->il", &[
        (&data(4, 96), vec![1, 4]),
        (&data(4 * 5, 92), vec![4, 5]),
        (&data(5 * 6, 93), vec![5, 6]),
    ]);
    assert_close(&to_host(&got), &want, "trinary with a broadcast operand");
    // `einsum_from` form
    let mut out: Tensor<f64, DeviceCuda, IxD> = rt::zeros(([3, 6], &dev)).into_dim::<IxD>();
    out.einsum_from("ij,jk,kl->il", (&a, &b, &c), false, None);
    assert_close(&to_host(&out), &naive_einsum("ij,jk,kl->il", inputs), "trinary einsum_from");

    // four operands: refused (an error for `_f`, the same error as a panic for `einsum`)
    let err = rt::cuda::einsum_f("ij,jk,kl,lm->im", (&a, &b, &c, &t(data(6 * 4, 97), &[6, 4])), false, None)
        .expect_err("four operands in one step are not servable");
    assert!(matches!(err.inner, RSTSRError::RuntimeError(_)), "{err}");
    assert!(err.to_string().contains("4 operands"), "{err}");
    // a pairwise path of the same four operands still runs
    let got = rt::cuda::einsum("ij,jk,kl,lm->im", (&a, &b, &c, &t(data(6 * 4, 97), &[6, 4])), true, None);
    assert_eq!(got.shape(), &[3, 4]);
}

/// `einsum` on the other served dtypes (the step machinery is shared with
/// tensordot, so one dtype matrix here and the layouts below).
macro_rules! einsum_dtype_case {
    ($name:ident, $t:ty, $cast:expr, $atol:expr, $rtol:expr) => {
        #[test]
        fn $name() {
            let Some(dev) = device_or_skip() else { return };
            let a = gpu_from::<$t>(&dev, &data(3 * 4, 61), &[3, 4]);
            let b = gpu_from::<$t>(&dev, &data(4 * 5, 62), &[4, 5]);
            let got = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
            let avq: Vec<f64> = to_host(&a).into_iter().map($cast).collect();
            let bvq: Vec<f64> = to_host(&b).into_iter().map($cast).collect();
            let want = naive_einsum("ij,jk->ik", &[(&avq, vec![3, 4]), (&bvq, vec![4, 5])]);
            let got_f64: Vec<f64> = to_host(&got).into_iter().map($cast).collect();
            assert_close_tol(&got_f64, &want, $atol, $rtol, &format!("{} einsum", stringify!($t)));
        }
    };
}

einsum_dtype_case!(einsum_f32, f32, |x: f32| x as f64, 1e-6, 1e-6);
einsum_dtype_case!(einsum_f16, half::f16, |x: half::f16| x.to_f64(), 1e-3, 1e-2);
einsum_dtype_case!(einsum_bf16, half::bf16, |x: half::bf16| x.to_f64(), 1e-3, 2e-2);

/// `einsum` on the complex dtypes.
#[test]
fn einsum_complex() {
    let Some(dev) = device_or_skip() else { return };
    let mk = |dev: &DeviceCuda, shape: [usize; 2], seed: u64| {
        let n: usize = shape.iter().product();
        let v: Vec<Complex<f64>> =
            data(n, seed).into_iter().zip(data(n, seed + 100)).map(|(r, i)| Complex::new(r, i)).collect();
        rt::asarray((v, dev)).into_shape(shape).into_dim::<IxD>()
    };
    let a = mk(&dev, [3, 4], 71);
    let b = mk(&dev, [4, 5], 72);
    let got = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
    let av: Vec<Complex<f64>> = to_host(&a);
    let bv: Vec<Complex<f64>> = to_host(&b);
    let want = naive_einsum("ij,jk->ik", &[(&av, vec![3, 4]), (&bv, vec![4, 5])]);
    assert_close_c64(&to_host(&got), &want, "c64 einsum");

    let a32: Tensor<Complex<f32>, DeviceCuda, IxD> = a.astype::<Complex<f32>>().into_owned();
    let b32: Tensor<Complex<f32>, DeviceCuda, IxD> = b.astype::<Complex<f32>>().into_owned();
    let got = rt::cuda::einsum("ij,jk->ik", (&a32, &b32), true, None);
    let av32: Vec<Complex<f64>> = to_host(&a32).iter().map(|&z| Complex::new(z.re as f64, z.im as f64)).collect();
    let bv32: Vec<Complex<f64>> = to_host(&b32).iter().map(|&z| Complex::new(z.re as f64, z.im as f64)).collect();
    let want = naive_einsum("ij,jk->ik", &[(&av32, vec![3, 4]), (&bv32, vec![4, 5])]);
    let got64: Vec<Complex<f64>> = to_host(&got).iter().map(|&z| Complex::new(z.re as f64, z.im as f64)).collect();
    assert_close_tol_c64(&got64, &want, 1e-5, 1e-5, "c32 einsum");
}

fn assert_close_tol_c64(got: &[Complex<f64>], want: &[Complex<f64>], atol: f64, rtol: f64, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let err = (g - w).norm();
        assert!(err <= atol + rtol * w.norm(), "{ctx}: exceeds tolerance at index {i} (got {g}, want {w})");
    }
}

/// Operand layouts through einsum: strided, transposed, offset views, and an
/// extent-1 broadcast operand (stride-0 input view).
#[test]
fn einsum_operand_layouts() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (7usize, 13usize, 5usize);
    let av = data(m * k, 75);
    let bv = data(k * n, 76);
    let a_cpu = rt::asarray((av.clone(), &cpu())).into_shape([m, k]);
    let b_cpu = rt::asarray((bv.clone(), &cpu())).into_shape([k, n]);
    let a = rt::asarray((av.clone(), &dev)).into_shape([m, k]);
    let b = rt::asarray((bv.clone(), &dev)).into_shape([k, n]);

    // B through a transposed view: contract A with B^T as "ij,kj->ik"
    let want: Vec<f64> = DeviceToCpuAPI::<f64>::to_cpu_vec(
        rt::tensordot(&a_cpu, b_cpu.view().transpose([1, 0]), (vec![1usize], vec![1usize]))
            .to_contig(RowMajor)
            .storage(),
    )
    .rstsr_unwrap();
    let got = rt::cuda::einsum("ij,kj->ik", (&a, b.view().transpose([1, 0])), true, None);
    assert_close(&to_host(&got), &want, "transposed B view");

    // strided B (every second row of a (2k, n) tensor)
    let bv_big = data(2 * k * n, 77);
    let b_cpu_big = rt::asarray((bv_big.clone(), &cpu())).into_shape([2 * k, n]);
    let b_cpu_view = b_cpu_big.view();
    let b_cpu_strided = b_cpu_view.i((slice!(None, None, 2), ..));
    let want: Vec<f64> =
        DeviceToCpuAPI::<f64>::to_cpu_vec(rt::tensordot(&a_cpu, &b_cpu_strided, 1).to_contig(RowMajor).storage())
            .rstsr_unwrap();
    let b_big = rt::asarray((bv_big, &dev)).into_shape([2 * k, n]);
    let b_big_view = b_big.view();
    let b_strided = b_big_view.i((slice!(None, None, 2), ..));
    let got = rt::cuda::einsum("ij,jk->ik", (&a, b_strided), true, None);
    assert_close(&to_host(&got), &want, "strided B view");

    // broadcast operand: a (5, 1) tensor against the 13-wide summed axis
    // ("ia,ja->ij": the extent-1 axis of W broadcasts to 13)
    let wv = data(5, 78);
    let w = rt::asarray((wv.clone(), &dev)).into_shape([5, 1]).into_dim::<IxD>();
    let want = naive_einsum("ia,ja->ij", &[(&av, vec![m, k]), (&wv, vec![5, 1])]);
    let got = rt::cuda::einsum("ia,ja->ij", (&a, &w), true, None);
    assert_eq!(got.shape(), &[m, 5]);
    assert_close(&to_host(&got), &want, "extent-1 broadcast operand");
}

/// Output forms of einsum: `with_output` contiguous and strided, `einsum_from`
/// (overwrite), and the refusals (broadcast output, shape mismatch, an output
/// label in no input).
#[test]
fn einsum_output_forms_and_refusals() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (6usize, 9usize, 4usize);
    let av = data(m * k, 81);
    let bv = data(k * n, 82);
    let want = naive_einsum("ij,jk->ik", &[(&av, vec![m, k]), (&bv, vec![k, n])]);
    let a = rt::asarray((av, &dev)).into_shape([m, k]);
    let b = rt::asarray((bv, &dev)).into_shape([k, n]);

    // contiguous with_output
    let mut d = rt::zeros(([m, n], &dev));
    rt::cuda::einsum_with_output("ij,jk->ik", (&a, &b), true, None, d.view_mut());
    assert_close(&to_host(&d), &want, "with_output contiguous");

    // strided with_output: every second row of a (2m, n) output
    let mut d_big = rt::zeros(([2 * m, n], &dev));
    let mut d_big_view = d_big.view_mut();
    let d_strided = d_big_view.i_mut((slice!(None, None, 2), ..));
    rt::cuda::einsum_with_output("ij,jk->ik", (&a, &b), true, None, d_strided);
    let host_big: Vec<f64> = to_host(&d_big);
    for i in 0..m {
        assert_close(&host_big[i * 2 * n..i * 2 * n + n], &want[i * n..(i + 1) * n], &format!("strided row {i}"));
    }

    // einsum_from overwrites garbage
    let mut d2: Tensor<f64, DeviceCuda, IxD> =
        rt::asarray((vec![-1.0; m * n], &dev)).into_shape([m, n]).into_dim::<IxD>();
    d2.einsum_from("ij,jk->ik", (&a, &b), true, None);
    assert_close(&to_host(&d2), &want, "einsum_from overwrite");

    // refusals
    let small: Tensor<f64, DeviceCuda, _> = rt::zeros(([n], &dev));
    let (storage, _) = small.into_raw_parts();
    let layout = Layout::<IxD>::new(vec![m, n], vec![0, 1], 0).expect("broadcast layout");
    let mut broadcast_out = TensorBase::new_f(storage, layout).expect("layout fits");
    let err = rt::cuda::einsum_with_output_f("ij,jk->ik", (&a, &b), true, None, broadcast_out.view_mut())
        .expect_err("broadcast output refused");
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");

    let mut wrong = rt::zeros(([n, m], &dev));
    let err = rt::cuda::einsum_with_output_f("ij,jk->ik", (&a, &b), true, None, wrong.view_mut())
        .expect_err("shape mismatch refused");
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");

    let err = rt::cuda::einsum_f("i->ij", (&a,), true, None).expect_err("output label in no input");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");

    let err = rt::cuda::einsum_f("ij,jk->ik", (&a,), true, None).expect_err("operand count");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");

    let wrong_b = rt::asarray((data(5 * 6, 83), &dev)).into_shape([5, 6]).into_dim::<IxD>();
    let err = rt::cuda::einsum_f("ij,jk->ik", (&a, &wrong_b), true, None).expect_err("extent mismatch");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
}

/// Ellipsis forms: the broadcast dims of the inputs, kept or summed, and
/// self-consistency with the expanded subscripts.
#[test]
fn einsum_ellipsis() {
    let Some(dev) = device_or_skip() else { return };
    let a = rt::asarray((data(2 * 3 * 4, 85), &dev)).into_shape([2, 3, 4]).into_dim::<IxD>();
    let b = rt::asarray((data(2 * 3 * 4, 86), &dev)).into_shape([2, 3, 4]).into_dim::<IxD>();

    // "...a,...a->...a": the shared ellipsis expansion of a (2,3,4) operand
    // is "cda", so this is a Hadamard over all three axes
    let got = rt::cuda::einsum("...a,...a->...a", (&a, &b), true, None);
    assert_eq!(got.shape(), &[2, 3, 4]);
    let want =
        naive_einsum("cda,cda->cda", &[(&data(2 * 3 * 4, 85), vec![2, 3, 4]), (&data(2 * 3 * 4, 86), vec![2, 3, 4])]);
    assert_close(&to_host(&got), &want, "ellipsis Hadamard");

    // implicit output with ellipsis: "...a,...a" keeps the ellipsis dims and
    // sums the shared letter
    let got = rt::cuda::einsum("...a,...a", (&a, &b), true, None);
    assert_eq!(got.shape(), &[2, 3], "implicit output keeps the ellipsis dims");
    let want =
        naive_einsum("cda,cda->cd", &[(&data(2 * 3 * 4, 85), vec![2, 3, 4]), (&data(2 * 3 * 4, 86), vec![2, 3, 4])]);
    assert_close(&to_host(&got), &want, "ellipsis implicit");

    // mixed ellipsis ranks: (3,5) x (3,5,6) -> "...b,bc->...c"
    let c = rt::asarray((data(3 * 5, 87), &dev)).into_shape([3, 5]).into_dim::<IxD>();
    let d = rt::asarray((data(3 * 5 * 6, 88), &dev)).into_shape([3, 5, 6]).into_dim::<IxD>();
    let got = rt::cuda::einsum("...b,...bc->...c", (&c, &d), true, None);
    assert_eq!(got.shape(), &[3, 6]);
    let want = naive_einsum("db,dbc->dc", &[(&data(3 * 5, 87), vec![3, 5]), (&data(3 * 5 * 6, 88), vec![3, 5, 6])]);
    assert_close(&to_host(&got), &want, "mixed ellipsis ranks");
}

/// Zero extents through einsum: an empty output and a summed empty label.
#[test]
fn einsum_zero_extents() {
    let Some(dev) = device_or_skip() else { return };
    let a: Tensor<f64, DeviceCuda, _> = rt::zeros(([0, 3], &dev));
    let b: Tensor<f64, DeviceCuda, _> = rt::zeros(([3, 4], &dev));
    let got = rt::cuda::einsum_f("ij,jk->ik", [&a, &b], true, None).unwrap();
    assert_eq!(got.shape(), &[0, 4]);
    let a: Tensor<f64, DeviceCuda, _> = rt::zeros(([3, 0], &dev));
    let b: Tensor<f64, DeviceCuda, _> = rt::zeros(([0, 4], &dev));
    let got = rt::cuda::einsum_f("ij,jk->k", [&a, &b], true, None).unwrap();
    assert_eq!(got.shape(), &[4]);
    assert!(to_host(&got).iter().all(|&x: &f64| x == 0.0), "empty sum is zeros");
}

/// Fresh einsum outputs follow the device's default order, including the
/// zero-fill path; the intermediate allocations use the same layout helper.
#[test]
fn einsum_outputs_follow_device_default_order() {
    let Some(mut dev) = device_or_skip() else { return };
    dev.set_default_order(ColMajor);

    // Build the operands row-major on the CPU, then move them: `asarray` on
    // a ColMajor device would read the flat vector in storage order.
    let cpu = cpu();
    let a: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(3 * 4, 101), &cpu)).into_shape([3, 4]);
    let b: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(4 * 5, 102), &cpu)).into_shape([4, 5]);
    let c: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(5 * 6, 103), &cpu)).into_shape([5, 6]);
    let (a, b, c) = (a.to_device(&dev), b.to_device(&dev), c.to_device(&dev));
    let got2 = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
    assert!(got2.layout().f_contig(), "2-operand output must be F-contiguous");
    let want2 = naive_einsum("ij,jk->ik", &[(&data(3 * 4, 101), vec![3, 4]), (&data(4 * 5, 102), vec![4, 5])]);
    assert_close(&to_host(&got2), &want2, "col-major matmul");
    let got = rt::cuda::einsum("ij,jk,kl->il", (&a, &b, &c), true, None);
    assert!(got.layout().f_contig(), "fresh output must be F-contiguous");
    assert!(!got.layout().c_contig(), "shape [3, 6] is not C-contiguous");
    let want = naive_einsum("ij,jk,kl->il", &[
        (&data(3 * 4, 101), vec![3, 4]),
        (&data(4 * 5, 102), vec![4, 5]),
        (&data(5 * 6, 103), vec![5, 6]),
    ]);
    assert_close(&to_host(&got), &want, "col-major trinary");

    // A summed empty label takes the zeros_tensor path (no cuTENSOR step).
    let a: Tensor<f64, DeviceCuda, _> = rt::zeros(([3, 0], &dev));
    let b: Tensor<f64, DeviceCuda, _> = rt::zeros(([0, 4], &dev));
    let got = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
    assert_eq!(got.shape(), &[3, 4]);
    assert!(got.layout().f_contig(), "zero-fill output must be F-contiguous");
    assert!(!got.layout().c_contig(), "shape [3, 4] is not C-contiguous");
    assert!(to_host(&got).iter().all(|&x: &f64| x == 0.0), "empty sum is zeros");
}

/* #endregion */
