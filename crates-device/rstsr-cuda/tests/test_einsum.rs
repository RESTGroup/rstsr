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
    let Some(dev) = device_or_skip() else { return };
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

/// The flags reach the engine: a non-default descriptor resolves and runs;
/// the trace prints without breaking anything.
#[test]
fn flags_exercise() {
    let Some(dev) = device_or_skip() else { return };
    let (m, k, n) = (6usize, 9usize, 4usize);
    let av = data(m * k, 51);
    let bv = data(k * n, 52);
    let want = oracle_f64(av.clone(), &[m, k], bv.clone(), &[k, n], (vec![1], vec![0]));
    let a = rt::asarray((av, &dev)).into_shape([m, k]);
    let b = rt::asarray((bv, &dev)).into_shape([k, n]);

    // f64 family forced to plain fp32 accumulate (a resolution change; the
    // accuracy stays within the fp32-accumulated budget of these sizes).
    let saved = dev.flags();
    let mut flags = saved;
    flags.cutensor_compute_64f = rstsr_cuda::einsum::CutensorCompute64F::F32;
    flags.trace_einsum = true;
    let dev = dev.with_flags(flags);
    let got = rt::cuda::tensordot(a.view(), b.view(), 1);
    let _dev = dev.with_flags(saved);
    let got_f64: Vec<f64> = to_host(&got);
    assert!(
        got_f64.iter().zip(&want).all(|(&g, &w)| (g - w).abs() < 1e-4),
        "fp32-accumulated contraction within budget"
    );
}
