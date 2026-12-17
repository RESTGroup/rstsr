//! CUDA hardware checks for `lstsq` on the normal-range thin-GESVD composition:
//! the f32/c32 (and f64/c64) normal-range matrix and vector forms under both
//! device orders, max-finite and independently scaled inputs, the near-consistent
//! residual absolute bound, the graded `rcond` fixture and the large-`m` default
//! clamp, the discriminating default-`rcond`/truncated-`x` fixture, rank-deficient
//! residual/minimum-norm behavior, zero-size/k=0/empty-batch slices and their
//! nonfinite contracts under a no-GESVD witness device, ownership/in-place
//! routes, the nonfinite `A`/`B` and `S`-guard contracts with slice attribution,
//! and NaN `rcond` refusal before GESVD.

use crate::backend::dtype::CudaDType;
use crate::backend::linalg::poisoned_f;
use crate::backend::prelude_dev::*;
use crate::host_nd;
use num::Complex;
use rstsr::prelude::linalg::LstsqResult;
use rstsr::prelude::*;
use rstsr_linalg_traits::stack::lstsq_plan;

type C = (f64, f64);

fn cadd(a: C, b: C) -> C {
    (a.0 + b.0, a.1 + b.1)
}
fn cscale(a: C, s: f64) -> C {
    (a.0 * s, a.1 * s)
}
fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cconj(a: C) -> C {
    (a.0, -a.1)
}
fn cnorm2(a: C) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

fn hadamard(i: usize, j: usize, size: usize) -> f64 {
    let parity = (i & j).count_ones() & 1;
    (if parity == 0 { 1.0 } else { -1.0 }) / (size as f64).sqrt()
}

fn phase(i: usize, j: usize, salt: usize) -> C {
    let q = ((i * 5 + j * 7 + salt * 3) % 8) as f64;
    let angle = q * std::f64::consts::FRAC_PI_4;
    (angle.cos(), angle.sin())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Full,
    Deficient,
}

/// Host analytic fixture: `A = P diag(s) Q^H`, `b = A x* + left-null component`,
/// the exact minimum-norm solution `x_expected` and residual sums
/// `residual_expected` (only for a tall full-rank slice; a rank-deficient tall
/// slice has no residual).
#[derive(Clone)]
struct Fixture {
    a: Vec<C>,
    b: Vec<C>,
    singular: Vec<f64>,
    x_expected: Vec<C>,
    residual_expected: Vec<f64>,
    m: usize,
    n: usize,
    k: usize,
    rank_expected: usize,
}

fn fixture_k(m: usize, n: usize, k: usize, scale: f64, kind: Kind, complex: bool) -> Fixture {
    let r = m.min(n);
    let ph = |i: usize, j: usize, salt: usize| if complex { phase(i, j, salt) } else { (1.0, 0.0) };
    let mut singular: Vec<f64> = (0..r).map(|i| 0.7 + 0.31 * i as f64).collect();
    if kind == Kind::Deficient {
        singular[r - 1] = 0.0;
    }
    let singular: Vec<f64> = singular.into_iter().map(|s| s * scale).collect();
    let mut singular_n = vec![0.0; n];
    singular_n[..r].copy_from_slice(&singular);
    let xstar: Vec<C> = (0..n)
        .flat_map(|j| {
            (0..k).map(move |q| {
                let re = 0.4 + ((j * 3 + q * 5) % 7) as f64 / 9.0;
                let im = if complex { ((j * 5 + q * 2) % 6) as f64 / 11.0 - 0.2 } else { 0.0 };
                (re, im)
            })
        })
        .collect();
    let qb = |j: usize, i: usize| cscale(ph(j, i, 2), hadamard(j, i, n));
    let mut a = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut value = (0.0, 0.0);
            for (kk, &sk) in singular.iter().take(r).enumerate() {
                let p = cscale(ph(i, kk, 1), hadamard(i, kk, m));
                let q = cscale(ph(j, kk, 2), hadamard(j, kk, n));
                value = cadd(value, cscale(cmul(p, cconj(q)), sk));
            }
            a[i * n + j] = value;
        }
    }
    let retained = if kind == Kind::Full { r } else { r - 1 };
    let mut x_expected = vec![(0.0, 0.0); n * k];
    for ki in 0..retained {
        for q in 0..k {
            let mut coeff = (0.0, 0.0);
            for l in 0..n {
                coeff = cadd(coeff, cmul(cconj(qb(l, ki)), xstar[l * k + q]));
            }
            for j in 0..n {
                x_expected[j * k + q] = cadd(x_expected[j * k + q], cmul(qb(j, ki), coeff));
            }
        }
    }
    let mut b = vec![(0.0, 0.0); m * k];
    for i in 0..m {
        for q in 0..k {
            let mut z = (0.0, 0.0);
            for j in 0..n {
                z = cadd(z, cmul(a[i * n + j], xstar[j * k + q]));
            }
            let mut orth = z;
            for kk in r..m {
                let amp = scale * (0.13 + 0.07 * ((kk + q) % 3) as f64);
                orth = cadd(orth, cscale(cscale(ph(i, kk, 3), hadamard(i, kk, m)), amp));
            }
            b[i * k + q] = orth;
        }
    }
    let residual_expected: Vec<f64> = if m > n && kind == Kind::Full {
        (0..k).map(|q| (r..m).map(|i| (scale * (0.13 + 0.07 * ((i + q) % 3) as f64)).powi(2)).sum()).collect()
    } else {
        vec![]
    };
    singular_n.sort_by(|a, b| b.partial_cmp(a).unwrap());
    Fixture { a, b, singular: singular_n, x_expected, residual_expected, m, n, k, rank_expected: retained }
}

fn rescale_fixture_b(mut f: Fixture, ratio: f64) -> Fixture {
    for v in &mut f.b {
        *v = cscale(*v, ratio);
    }
    for v in &mut f.x_expected {
        *v = cscale(*v, ratio);
    }
    for v in &mut f.residual_expected {
        *v *= ratio * ratio;
    }
    f
}

struct Out<T, R> {
    x: Tensor<T, DeviceCuda, IxD>,
    s: Tensor<R, DeviceCuda, IxD>,
    rank: Tensor<usize, DeviceCuda, IxD>,
    residuals: Tensor<R, DeviceCuda, IxD>,
}

trait Probe: 'static {
    type T: CudaDType;
    type R: CudaDType;

    const LABEL: &'static str;
    const IS_COMPLEX: bool;
    const EPS: f64;
    const MAX_FINITE: f64;
    /// Largest representable value of `R` strictly below 1.
    const ONE_BELOW: f64;

    fn make_r(x: f64) -> Self::R;
    /// `effective_rcond * s0` in the probe's real arithmetic (the reference
    /// impl's cutoff comparison precision).
    fn cutoff(rcond: f64, s0: f64) -> f64;
    fn upload(v: &[C], shape: &[usize], order: FlagOrder, dev: &DeviceCuda) -> Tensor<Self::T, DeviceCuda, IxD>;
    fn run(
        a: TensorReference<'_, Self::T, DeviceCuda, IxD>,
        b: TensorReference<'_, Self::T, DeviceCuda, IxD>,
        rcond: Option<Self::R>,
    ) -> Result<Out<Self::T, Self::R>>;
    fn host_t(t: &Tensor<Self::T, DeviceCuda, IxD>) -> Vec<C>;
    fn host_r(t: &Tensor<Self::R, DeviceCuda, IxD>) -> Vec<f64>;
}

macro_rules! define_probe {
    ($probe:ident, $label:literal, $complex:expr, $t:ty, $r:ty, $eps:expr, $maxf:expr, $below:expr, $make:expr, $parts:expr) => {
        struct $probe;

        impl Probe for $probe {
            type T = $t;
            type R = $r;

            const LABEL: &'static str = $label;
            const IS_COMPLEX: bool = $complex;
            const EPS: f64 = $eps;
            const MAX_FINITE: f64 = $maxf;
            const ONE_BELOW: f64 = $below;

            fn make_r(x: f64) -> Self::R {
                x as $r
            }

            fn cutoff(rcond: f64, s0: f64) -> f64 {
                (rcond as $r * s0 as $r) as f64
            }

            fn upload(v: &[C], shape: &[usize], order: FlagOrder, dev: &DeviceCuda) -> Tensor<$t, DeviceCuda, IxD> {
                if v.is_empty() || shape.iter().product::<usize>() == 0 {
                    let t = zeros_f((shape.to_vec(), dev)).unwrap();
                    return match order {
                        RowMajor => t,
                        ColMajor => t.into_contig(ColMajor),
                    };
                }
                let data: Vec<$t> = v.iter().map(|c| ($make)(*c)).collect();
                let layout = shape.to_vec().c();
                let t = rt::asarray((data, layout, dev)).into_dim::<IxD>();
                match order {
                    RowMajor => t,
                    ColMajor => t.into_contig(ColMajor),
                }
            }

            fn run(
                a: TensorReference<'_, $t, DeviceCuda, IxD>,
                b: TensorReference<'_, $t, DeviceCuda, IxD>,
                rcond: Option<$r>,
            ) -> Result<Out<$t, $r>> {
                let res = match rcond {
                    Some(rc) => rt::linalg::lstsq_f((a.view(), b.view(), rc)),
                    None => rt::linalg::lstsq_f((a.view(), b.view())),
                }?;
                let LstsqResult { x, residuals, rank, s } = res;
                Ok(Out { x, s, rank, residuals })
            }

            fn host_t(t: &Tensor<$t, DeviceCuda, IxD>) -> Vec<C> {
                host_nd(t).into_iter().map(|v| ($parts)(v)).collect()
            }

            fn host_r(t: &Tensor<$r, DeviceCuda, IxD>) -> Vec<f64> {
                host_nd(t).into_iter().map(|v| v as f64).collect()
            }
        }
    };
}

define_probe!(
    F32Probe,
    "f32",
    false,
    f32,
    f32,
    f32::EPSILON as f64,
    f32::MAX as f64,
    1.0 - f32::EPSILON as f64 / 2.0,
    |c: C| c.0 as f32,
    |v: f32| (v as f64, 0.0)
);
define_probe!(
    F64Probe,
    "f64",
    false,
    f64,
    f64,
    f64::EPSILON,
    f64::MAX,
    1.0 - f64::EPSILON / 2.0,
    |c: C| c.0,
    |v: f64| (v, 0.0)
);
define_probe!(
    C32Probe,
    "c32",
    true,
    Complex<f32>,
    f32,
    f32::EPSILON as f64,
    f32::MAX as f64,
    1.0 - f32::EPSILON as f64 / 2.0,
    |c: C| Complex::new(c.0 as f32, c.1 as f32),
    |v: Complex<f32>| (v.re as f64, v.im as f64)
);
define_probe!(
    C64Probe,
    "c64",
    true,
    Complex<f64>,
    f64,
    f64::EPSILON,
    f64::MAX,
    1.0 - f64::EPSILON / 2.0,
    |c: C| Complex::new(c.0, c.1),
    |v: Complex<f64>| (v.re, v.im)
);

fn default_dev(order: FlagOrder) -> DeviceCuda {
    let mut dev = DeviceCuda::default();
    dev.set_default_order(order);
    dev
}

fn dev_with(order: FlagOrder, edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    edit(&mut flags);
    let mut dev = DeviceCuda::new(0).with_flags(flags);
    dev.set_default_order(order);
    dev
}

fn err_msg<T>(res: Result<T>) -> String {
    match res {
        Ok(_) => panic!("the call should have failed"),
        Err(e) => format!("{e:?}").replace('\n', " "),
    }
}

fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Gather slice `s` of a batch tensor from row-major host data over the
/// device-order shape (batch leading for `RowMajor`, trailing for `ColMajor`).
fn gather_batch<T: Copy>(host: &[T], inner: &[usize], batch: usize, s: usize, order: FlagOrder) -> Vec<T> {
    let inner_len = inner.iter().product::<usize>();
    match order {
        RowMajor => host[s * inner_len..(s + 1) * inner_len].to_vec(),
        ColMajor => (0..inner_len).map(|c| host[c * batch + s]).collect(),
    }
}

fn rel_err(got: &[C], want: &[C]) -> f64 {
    let den = want.iter().map(|v| cnorm2(*v)).sum::<f64>().sqrt().max(1e-300);
    let num = got
        .iter()
        .zip(want)
        .map(|(g, w)| {
            let d = (g.0 - w.0, g.1 - w.1);
            cnorm2(d)
        })
        .sum::<f64>()
        .sqrt();
    num / den
}

fn shape_ok<T, R>(out: &Out<T, R>, plan: &rstsr_linalg_traits::stack::LstsqPlan, order: FlagOrder) -> bool
where
    T: CudaDType,
    R: CudaDType,
{
    shape_ok_fields(&out.x, &out.s, &out.rank, &out.residuals, plan, order)
}

fn shape_ok_fields<T, R>(
    x: &Tensor<T, DeviceCuda, IxD>,
    s: &Tensor<R, DeviceCuda, IxD>,
    rank: &Tensor<usize, DeviceCuda, IxD>,
    residuals: &Tensor<R, DeviceCuda, IxD>,
    plan: &rstsr_linalg_traits::stack::LstsqPlan,
    order: FlagOrder,
) -> bool
where
    T: CudaDType,
    R: CudaDType,
{
    x.shape() == plan.x_shape(order).as_slice()
        && s.shape() == plan.s_shape(order).as_slice()
        && rank.shape() == plan.rank_shape().as_slice()
        && residuals.shape() == plan.residual_shape(order).as_slice()
}

/// The shared normal-range cell: analytic fixture, exact expected solution and
/// residual (the documented absolute bound), rank and singular-value checks.
fn normal_cell<P: Probe>(dev: &DeviceCuda, order: FlagOrder, f: &Fixture, is_vec: bool) {
    let (m, n, k) = (f.m, f.n, f.k);
    let b_shape = if is_vec { vec![m] } else { vec![m, k] };
    let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq").unwrap();
    let a = P::upload(&f.a, &[m, n], order, dev);
    let b = P::upload(&f.b, &b_shape, order, dev);
    let out = P::run(TensorReference::from(a.view()), TensorReference::from(b.view()), None)
        .unwrap_or_else(|e| panic!("{} {}x{} form={} order={order:?}: {e}", P::LABEL, m, n, is_vec));
    assert!(shape_ok(&out, &plan, order), "{} shapes, {m}x{n}", P::LABEL);
    let rank = host_nd(&out.rank);
    assert_eq!(rank, vec![f.rank_expected], "{} rank, {m}x{n} {order:?}", P::LABEL);

    let x_h = P::host_t(&out.x);
    let x_want: Vec<C> = if is_vec { f.x_expected[..n].to_vec() } else { f.x_expected.clone() };
    let xtol = if P::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let xrel = rel_err(&x_h, &x_want);
    assert!(x_h.iter().all(|v| v.0.is_finite() && v.1.is_finite()), "{} x finite", P::LABEL);
    assert!(xrel <= xtol, "{} x rel={xrel:.3e} > {xtol:.1e}, {m}x{n} {order:?}", P::LABEL);

    let s_h = P::host_r(&out.s);
    assert!(s_h.iter().all(|v| v.is_finite()), "{} s finite", P::LABEL);
    assert!(s_h.windows(2).all(|w| w[0] >= w[1]), "{} s descending", P::LABEL);
    let s0 = f.singular.iter().copied().fold(0.0f64, f64::max).max(1e-300);
    let srel = s_h.iter().zip(&f.singular).map(|(g, e)| (g - e).abs() / s0).fold(0.0f64, f64::max);
    let stol = if P::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    assert!(srel <= stol, "{} s rel={srel:.3e} > {stol:.1e}, {m}x{n} {order:?}", P::LABEL);

    let r_h = P::host_r(&out.residuals);
    if f.rank_expected < n && m > n {
        assert!(!r_h.is_empty() && r_h.iter().all(|v| v.is_nan()), "{} rank-def residual NaN", P::LABEL);
    } else if m > n && f.rank_expected == n {
        let want = if is_vec { vec![f.residual_expected[0]] } else { f.residual_expected.clone() };
        assert_eq!(r_h.len(), want.len(), "{} residual len", P::LABEL);
        let bnorm: Vec<f64> =
            (0..k).map(|q| (0..m).map(|i| cnorm2(f.b[if is_vec { i } else { i * k + q }])).sum::<f64>()).collect();
        for (col, (got, want)) in r_h.iter().zip(&want).enumerate() {
            let bound = 8.0 * P::EPS * (m as f64).sqrt() * bnorm[col].sqrt() * want.sqrt()
                + 64.0 * m as f64 * P::EPS * P::EPS * bnorm[col];
            assert!(
                (got - want).abs() <= bound && *got >= 0.0,
                "{} residual rel col {col}: got={got:.6e} want={want:.6e} bound={bound:.6e}",
                P::LABEL
            );
        }
    } else {
        assert!(r_h.is_empty(), "{} residual must be empty for m<=n, got {r_h:?}", P::LABEL);
    }
}

fn normal_range<P: Probe>() {
    let order_list = [RowMajor, ColMajor];
    for order in order_list {
        let dev = default_dev(order);
        for (m, n) in [(8usize, 4usize), (4usize, 8usize)] {
            for is_vec in [false, true] {
                let k = if is_vec { 1 } else { 2 };
                let f = fixture_k(m, n, k, 1.0, Kind::Full, P::IS_COMPLEX);
                normal_cell::<P>(&dev, order, &f, is_vec);
            }
            // rank-deficient tall: residual NaN; rank-deficient wide: minimum-norm x
            let f = fixture_k(m, n, 2, 1.0, Kind::Deficient, P::IS_COMPLEX);
            normal_cell::<P>(&dev, order, &f, false);
        }
    }
}

/// `A` scale and independent `A`/`B` scales in the claimed normal band.
fn scaled_range<P: Probe>() {
    let (m, n) = (8usize, 4usize);
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        let scales: &[f64] = if P::LABEL.contains("64") { &[1.0, 1e150, 1e-150] } else { &[1.0, 1e15, 1e-15] };
        for &sa in scales {
            let f = fixture_k(m, n, 2, sa, Kind::Full, P::IS_COMPLEX);
            normal_cell::<P>(&dev, order, &f, false);
        }
        let pairs: &[(f64, f64)] =
            if P::LABEL.contains("64") { &[(1e-50, 1e50), (1e50, 1e-50)] } else { &[(1e-5, 1e5), (1e5, 1e-5)] };
        for &(sa, sb) in pairs {
            let base = fixture_k(m, n, 2, sa, Kind::Full, P::IS_COMPLEX);
            let f = rescale_fixture_b(base, sb / sa);
            normal_cell::<P>(&dev, order, &f, false);
        }
    }
}

/// Near-consistent residuals: the projection residual is limited by cancellation
/// and obeys the documented absolute bound. Also checks the projection geometry
/// `A^H (b - A x) ~ 0` on the host solution.
fn near_consistent<P: Probe>() {
    let (m, n, k) = (8usize, 4usize, 2usize);
    let alphas: &[f64] = if P::LABEL.contains("64") { &[0.0, 1e-8, 1e-4, 1e-2] } else { &[0.0, 1e-4, 1e-2] };
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        for &alpha in alphas {
            // fixture_k's built-in residual amplitude is ~0.13-0.27; scale the
            // right-hand side so the realized relative residual is `alpha`.
            let f0 = fixture_k(m, n, k, 1.0, Kind::Full, P::IS_COMPLEX);
            let f = if alpha == 0.0 {
                // exact consistent: b = A x* with no null component
                let mut f = f0;
                for i in 0..m {
                    for q in 0..k {
                        let mut z = (0.0, 0.0);
                        for j in 0..n {
                            let x_jq = f.x_expected[j * k + q];
                            z = cadd(z, cmul(f.a[i * n + j], x_jq));
                        }
                        f.b[i * k + q] = z;
                    }
                }
                f.residual_expected = vec![0.0; k];
                f
            } else {
                let ratio = alpha / 0.2;
                let mut f = rescale_fixture_b(f0, 1.0);
                for v in &mut f.b {
                    *v = cscale(*v, ratio);
                }
                for v in &mut f.x_expected {
                    *v = cscale(*v, ratio);
                }
                for v in &mut f.residual_expected {
                    *v *= ratio * ratio;
                }
                f
            };
            let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq").unwrap();
            let a = P::upload(&f.a, &[m, n], order, &dev);
            let b = P::upload(&f.b, &[m, k], order, &dev);
            let out = P::run(a.view().into(), b.view().into(), None).unwrap();
            assert!(shape_ok(&out, &plan, order));
            assert_eq!(host_nd(&out.rank), vec![n]);
            let x_h = P::host_t(&out.x);
            let r_h = P::host_r(&out.residuals);
            let xtol = if P::LABEL.contains("64") { 1e-10 } else { 5e-4 };
            assert!(rel_err(&x_h, &f.x_expected) <= xtol, "near x order={order:?} alpha={alpha:e}");
            for col in 0..k {
                let bnorm2: f64 = (0..m).map(|i| cnorm2(f.b[i * k + col])).sum();
                let want = f.residual_expected[col];
                let bound = 8.0 * P::EPS * (m as f64).sqrt() * bnorm2.sqrt() * want.sqrt()
                    + 64.0 * m as f64 * P::EPS * P::EPS * bnorm2;
                let got = r_h[col];
                assert!(
                    (got - want).abs() <= bound,
                    "{} near residual alpha={alpha:e} col={col}: got={got:.6e} want={want:.6e} bound={bound:.6e}",
                    P::LABEL
                );
                // projection geometry: A^H (b - A x) vanishes for the exact projection
                let mut rvec = vec![(0.0, 0.0); m];
                for i in 0..m {
                    let mut ax = (0.0, 0.0);
                    for j in 0..n {
                        ax = cadd(ax, cmul(f.a[i * n + j], x_h[j * k + col]));
                    }
                    rvec[i] = (f.b[i * k + col].0 - ax.0, f.b[i * k + col].1 - ax.1);
                }
                let anorm = f.a.iter().map(|v| cnorm2(*v)).sum::<f64>().sqrt().max(1e-300);
                let bnorm = bnorm2.sqrt().max(1e-300);
                let geom_tol = if P::LABEL.contains("64") { 1e-10 } else { 1e-3 };
                for j in 0..n {
                    let mut dot = (0.0, 0.0);
                    for i in 0..m {
                        dot = cadd(dot, cmul(cconj(f.a[i * n + j]), rvec[i]));
                    }
                    assert!(cnorm2(dot).sqrt() <= geom_tol * anorm * bnorm, "A^H r geometry, alpha={alpha:e}");
                }
            }
        }
    }
}

#[test]
fn norm_range_all_four_dtypes() {
    require_device!();
    normal_range::<F32Probe>();
    normal_range::<C32Probe>();
    normal_range::<F64Probe>();
    normal_range::<C64Probe>();
}

#[test]
fn norm_scaled_and_near_consistent() {
    require_device!();
    scaled_range::<F32Probe>();
    scaled_range::<C32Probe>();
    scaled_range::<F64Probe>();
    scaled_range::<C64Probe>();
    near_consistent::<F32Probe>();
    near_consistent::<C32Probe>();
    near_consistent::<F64Probe>();
    near_consistent::<C64Probe>();
}

/// `A = B = MAX * I` (2x2, unscaled): rank 2, `s ~ MAX`, `x ~ I`, empty residual.
#[test]
fn max_finite_identity() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        fn run<P: Probe>(dev: &DeviceCuda, order: FlagOrder) {
            let max = P::MAX_FINITE;
            let a = [(max, 0.0), (0.0, 0.0), (0.0, 0.0), (max, 0.0)];
            let b = [(max, 0.0), (0.0, 0.0), (0.0, 0.0), (max, 0.0)];
            let a_t = P::upload(&a, &[2, 2], order, dev);
            let b_t = P::upload(&b, &[2, 2], order, dev);
            let out = P::run(a_t.view().into(), b_t.view().into(), None).unwrap();
            let plan = lstsq_plan(&[2, 2], &[2, 2], order, "lstsq").unwrap();
            assert!(shape_ok(&out, &plan, order));
            assert_eq!(host_nd(&out.rank), vec![2]);
            let x = P::host_t(&out.x);
            let want = [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
            let tol = if P::LABEL.contains("64") { 2e-11 } else { 2e-4 };
            assert!(rel_err(&x, &want) <= tol, "{} max-finite x: {x:?}", P::LABEL);
            let s = P::host_r(&out.s);
            assert!(s.iter().all(|v| v.is_finite()), "{} max-finite s", P::LABEL);
            let serr = s.iter().map(|v| (v - max).abs() / max).fold(0.0f64, f64::max);
            assert!(serr <= if P::LABEL.contains("64") { 2e-12 } else { 2e-6 }, "{} max-finite s err {serr}", P::LABEL);
            assert!(P::host_r(&out.residuals).is_empty(), "{} max-finite residual empty", P::LABEL);
        }
        run::<F32Probe>(&dev, order);
        run::<C32Probe>(&dev, order);
        run::<F64Probe>(&dev, order);
        run::<C64Probe>(&dev, order);
    }
}

/// The graded diagonal fixture (`m=8`, `n=5`, scales `1, 1e-1, ..., 1e-4`) with
/// the adopted `rcond` clamp and strict descending-prefix rank; includes the
/// default, explicit graded boundaries (`s_i / s_0`), `±inf`, `-0.0` and the
/// largest value below 1. The expected rank is folded from the measured `S`.
fn graded_rcond<P: Probe>(dev: &DeviceCuda, order: FlagOrder) {
    let scales = [1.0, 1e-1, 1e-2, 1e-3, 1e-4];
    let (m, n, k) = (8usize, 5usize, 2usize);
    let mut a_data = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            if i == j {
                a_data[i * n + j] = (scales[j], 0.0);
            }
        }
    }
    let b_data: Vec<C> = (0..m * k).map(|j| ((((j * 7 + 3) % 11) as f64 - 5.0) / 3.0, 0.0)).collect();
    let a = P::upload(&a_data, &[m, n], order, dev);
    let b = P::upload(&b_data, &[m, k], order, dev);
    let rcond_list: Vec<Option<f64>> = {
        let mut v = vec![
            None,
            Some(1e-6),
            Some(3e-2),
            Some(5e-2),
            Some(1e-1),
            Some(1e-2),
            Some(1e-3),
            Some(1e-4),
            Some(0.0),
            Some(-0.0),
            Some(-1.0),
            Some(1.0),
            Some(2.0),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(P::ONE_BELOW),
        ];
        v.push(Some(P::EPS * m.max(n) as f64));
        v
    };
    let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq").unwrap();
    let mut x_default = Vec::new();
    for rc in rcond_list {
        let out = match rc {
            None => P::run(a.view().into(), b.view().into(), None).unwrap(),
            Some(r) => P::run(a.view().into(), b.view().into(), Some(P::make_r(r))).unwrap(),
        };
        assert!(shape_ok(&out, &plan, order));
        let rcond = rc.unwrap_or_else(|| P::EPS * m.max(n) as f64);
        let clamped = if rcond <= 0.0 || rcond >= 1.0 { P::EPS } else { rcond };
        let s_host = P::host_r(&out.s);
        assert_eq!(s_host.len(), n, "graded S length, rcond {rc:?} order {order:?}");
        assert!(s_host.iter().all(|v| v.is_finite()), "graded S finite, rcond {rc:?}: {s_host:?}");
        assert!(s_host.windows(2).all(|w| w[0] >= w[1]), "graded S nonincreasing, rcond {rc:?}: {s_host:?}");
        let cutoff = P::cutoff(clamped, s_host[0]);
        let expected = s_host.iter().take_while(|s| **s > cutoff).count();
        assert_eq!(host_nd(&out.rank), vec![expected], "rcond {rc:?} order {order:?}");
        let r = P::host_r(&out.residuals);
        assert_eq!(r.len(), k);
        if expected < n {
            assert!(r.iter().all(|v| v.is_nan()), "rank-def residual NaN, rcond {rc:?}");
        } else {
            assert!(r.iter().all(|v| v.is_finite() && *v >= 0.0), "full-rank residual finite, rcond {rc:?}");
        }
        let x = P::host_t(&out.x);
        if rc == Some(-1.0) {
            let tol = if P::LABEL.contains("64") { 1e-12 } else { 1e-6 };
            assert!(rel_err(&x, &x_default) <= tol, "rcond -1 equals default x");
        }
        if rc.is_none() {
            x_default = x;
        }
    }
}

#[test]
fn rcond_graded_fixture() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        graded_rcond::<F32Probe>(&dev, order);
        graded_rcond::<C32Probe>(&dev, order);
        graded_rcond::<F64Probe>(&dev, order);
        graded_rcond::<C64Probe>(&dev, order);
    }
}

/// The discriminating 8x5 fixture as a diagonal matrix with scales
/// `[1, 4 eps, 0.25 eps, 0.05 eps, 0.01 eps]`. Default `eps * max(m, n)` must
/// yield rank 1 and explicit `eps` rank 2; the truncated solution is checked
/// against `b_j / s_j` using each call's measured `S`.
fn default_rcond_discriminating<P: Probe>(dev: &DeviceCuda, order: FlagOrder) {
    let (m, n, k) = (8usize, 5usize, 2usize);
    let scales = [1.0, 4.0 * P::EPS, 0.25 * P::EPS, 0.05 * P::EPS, 0.01 * P::EPS];
    let mut a_data = vec![(0.0, 0.0); m * n];
    for j in 0..n {
        a_data[j * n + j] = (scales[j], 0.0);
    }
    let b_data: Vec<C> = (0..m * k)
        .map(|idx| {
            let (i, q) = (idx / k, idx % k);
            let re = 0.5 + 0.25 * i as f64 + 0.125 * q as f64;
            let im = if P::IS_COMPLEX { 0.1 * q as f64 - 0.05 } else { 0.0 };
            (re, im)
        })
        .collect();
    let a = P::upload(&a_data, &[m, n], order, dev);
    let b = P::upload(&b_data, &[m, k], order, dev);
    let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq").unwrap();
    let default_cut = P::EPS * m.max(n) as f64;
    let eps_cut = P::EPS;

    let default_out = P::run(a.view().into(), b.view().into(), None).unwrap();
    let eps_out = P::run(a.view().into(), b.view().into(), Some(P::make_r(P::EPS))).unwrap();
    for (label, out) in [("default", &default_out), ("explicit-eps", &eps_out)] {
        assert!(shape_ok(out, &plan, order), "{label} shapes");
    }

    let check = |label: &str, out: &Out<P::T, P::R>, cutoff: f64, want_rank: usize| -> Vec<C> {
        let s_host = P::host_r(&out.s);
        assert_eq!(s_host.len(), n, "{label} S length");
        assert!(s_host.iter().all(|v| v.is_finite()), "{label} S finite: {s_host:?}");
        assert!(s_host.windows(2).all(|w| w[0] >= w[1]), "{label} S nonincreasing: {s_host:?}");
        let cutoff_r = P::cutoff(cutoff, s_host[0]);
        let measured_rank = s_host.iter().take_while(|v| **v > cutoff_r).count();
        assert_eq!(measured_rank, want_rank, "{label} measured-S rank: s={s_host:?} cutoff={cutoff:e}");
        assert_eq!(host_nd(&out.rank), vec![want_rank], "{label} reported rank: s={s_host:?}");
        let mut x_want = vec![(0.0, 0.0); n * k];
        for q in 0..k {
            for j in 0..want_rank {
                let bv = b_data[j * k + q];
                let sv = s_host[j];
                x_want[j * k + q] = (bv.0 / sv, bv.1 / sv);
            }
        }
        let x_got = P::host_t(&out.x);
        let tol = if P::LABEL.contains("64") { 1e-9 } else { 1e-3 };
        let err = rel_err(&x_got, &x_want);
        assert!(
            err <= tol,
            "{label} truncated x relative error {err:e} > {tol:e}; got={x_got:?} want={x_want:?} s={s_host:?}"
        );
        assert!(x_got.iter().all(|v| v.0.is_finite() && v.1.is_finite()), "{label} x finite: {x_got:?}");
        x_got
    };

    // The fixture only discriminates when the measured spectrum straddles both
    // cutoffs: s1 lies strictly between explicit eps and default eps * max(m, n),
    // and s2 lies below explicit eps.
    let s_def = P::host_r(&default_out.s);
    assert!(s_def[0] > default_cut, "s0 above default cutoff: {s_def:?}");
    assert!(s_def[1] < default_cut && s_def[1] > eps_cut, "s1 strictly between cutoffs: {s_def:?}");
    assert!(s_def[2] < eps_cut, "s2 below explicit eps: {s_def:?}");

    let x_default = check("default", &default_out, default_cut, 1);
    let x_eps = check("explicit-eps", &eps_out, eps_cut, 2);
    let tol = if P::LABEL.contains("64") { 1e-9 } else { 1e-3 };
    for q in 0..k {
        let row1_default = x_default[k + q];
        let row1_eps = x_eps[k + q];
        assert!(row1_eps.0.abs() + row1_eps.1.abs() > 0.0, "explicit-eps row 1 is nonzero");
        assert!(
            row1_default.0.abs() + row1_default.1.abs() <= tol * (row1_eps.0.abs() + row1_eps.1.abs()),
            "default x truncates row 1: default={row1_default:?} eps={row1_eps:?}"
        );
    }
}

#[test]
fn default_rcond_discriminating_and_truncated_x() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        default_rcond_discriminating::<F32Probe>(&dev, order);
        default_rcond_discriminating::<C32Probe>(&dev, order);
        default_rcond_discriminating::<F64Probe>(&dev, order);
        default_rcond_discriminating::<C64Probe>(&dev, order);
    }
}

/// With `m = 2^23 + 1` in f32 the default `eps * max(m, n)` exceeds 1 and is
/// clamped to eps: the singular values `[1, 1]` both survive (a literal cutoff
/// would report rank 0). `x = [1, 1]` and the residual sum is `m - 2`.
#[test]
fn default_rcond_huge_m_is_clamped_f32() {
    require_device!();
    let m = 8_388_609usize;
    let n = 2usize;
    // The row-major GESVD bridge packs through `relayout2d`, whose grid admits
    // at most 65535*32 = 2_097_120 rows; m = 2^23+1 exceeds that existing
    // bridge limit, so the clamp cell runs on a column-major device (no pack).
    let order = ColMajor;
    let dev = default_dev(order);
    let a = eye_f((m, n, 0isize, order, &dev)).unwrap().into_dim::<Ix2>();
    let b: Tensor<f32, DeviceCuda, Ix1> = ones_f(([m], &dev)).unwrap().into_dim::<Ix1>();
    let out = rt::linalg::lstsq_f((a.view(), b.view())).expect("large-m default rcond");
    assert_eq!(host_nd(&out.rank), vec![2], "clamped default rank");
    assert_eq!(out.x.shape(), &[n], "x shape");
    assert_eq!(out.s.shape(), &[n], "s shape");
    assert!(out.residuals.shape().is_empty(), "vector residual shape");
    let x = host_nd(&out.x);
    let want = [1.0f32, 1.0f32];
    let xerr = x.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
    assert!(xerr <= 1e-4, "x={x:?}");
    let s = host_nd(&out.s);
    assert!(s.iter().all(|v| v.is_finite()), "s finite: {s:?}");
    let res = host_nd(&out.residuals)[0];
    let want_res = (m - 2) as f32;
    assert!((res - want_res).abs() <= 8e-6 * want_res.abs(), "residual {res} vs expected {want_res}");
}

/// Zero-size / empty-batch slices must not call GESVD: an `Emulated` rule list
/// with `verify_compute` and `linalg_check_info` makes any GESVD call fail.
fn zero_size_witness<P: Probe>() {
    for order in [RowMajor, ColMajor] {
        let dev = dev_with(order, |f| {
            let mut rules = Vec::new();
            let policy = ComputePolicy::Emulated;
            if let Ok(r) = ComputeRule::for_dtype_f::<f32>(policy) {
                rules.push(r);
            }
            if let Ok(r) = ComputeRule::for_dtype_f::<f64>(policy) {
                rules.push(r);
            }
            if let Ok(r) = ComputeRule::for_dtype_f::<num::Complex<f32>>(policy) {
                rules.push(r);
            }
            if let Ok(r) = ComputeRule::for_dtype_f::<num::Complex<f64>>(policy) {
                rules.push(r);
            }
            f.compute_fallback = rules;
            f.verify_compute = true;
            f.linalg_check_info = true;
        });
        // m = 0, n = 4, matrix and vector
        for (is_vec, k) in [(false, 2usize), (true, 1usize)] {
            let (m, n) = (0usize, 4usize);
            let b_shape = if is_vec { vec![m] } else { vec![m, k] };
            let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq").unwrap();
            let a = P::upload(&[], &[m, n], order, &dev);
            let b = P::upload(&[], &b_shape, order, &dev);
            let out = P::run(a.view().into(), b.view().into(), None).expect("m=0 must not call GESVD");
            assert!(shape_ok(&out, &plan, order));
            assert!(P::host_t(&out.x).iter().all(|v| v.0 == 0.0 && v.1 == 0.0));
            assert!(P::host_r(&out.s).is_empty());
            assert!(P::host_r(&out.residuals).is_empty());
            assert_eq!(host_nd(&out.rank), vec![0]);
        }
        // n = 0 < m: residual sums |b|^2
        for (is_vec, k) in [(false, 2usize), (true, 1usize)] {
            let (m, n) = (4usize, 0usize);
            let b_shape = if is_vec { vec![m] } else { vec![m, k] };
            let b_data: Vec<C> = (0..m * k).map(|j| ((j + 1) as f64, 0.0)).collect();
            let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq").unwrap();
            let a = P::upload(&[], &[m, n], order, &dev);
            let b = P::upload(&b_data, &b_shape, order, &dev);
            let out = P::run(a.view().into(), b.view().into(), None).expect("n=0 must not call GESVD");
            assert!(shape_ok(&out, &plan, order));
            assert!(P::host_t(&out.x).is_empty() && P::host_r(&out.s).is_empty());
            assert_eq!(host_nd(&out.rank), vec![0]);
            let r = P::host_r(&out.residuals);
            let expect: Vec<f64> = if is_vec {
                vec![(1..=m as i64).map(|v| (v * v) as f64).sum()]
            } else {
                (0..k).map(|q| (0..m).map(|i| ((i * k + q + 1) as f64).powi(2)).sum()).collect()
            };
            let tol = if P::LABEL.contains("64") { 1e-12 } else { 1e-4 };
            for (g, w) in r.iter().zip(&expect) {
                assert!((g - w).abs() <= tol * w.abs(), "n=0 residual got={g} want={w}");
            }
        }
        // n = 0 < m with nonfinite B: no GESVD/error/poison; residuals still
        // propagate per column and finite columns keep their finite sum. A has
        // no elements at n = 0, so the nonfinite payload lives in B.
        let (m, n, k) = (4usize, 0usize, 3usize);
        let mut b_mixed = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_mixed[i * k] = (f64::NAN, 0.0);
            b_mixed[i * k + 1] = (f64::INFINITY, 0.0);
            b_mixed[i * k + 2] = (0.5 + 0.1 * i as f64, 0.0);
        }
        let a = P::upload(&[], &[m, n], order, &dev);
        let b = P::upload(&b_mixed, &[m, k], order, &dev);
        let plan = lstsq_plan(&[m, n], &[m, k], order, "lstsq").unwrap();
        let out = P::run(a.view().into(), b.view().into(), None)
            .unwrap_or_else(|e| panic!("n=0 with nonfinite B must not call GESVD: {e}"));
        assert!(shape_ok(&out, &plan, order), "n=0 nonfinite B shapes");
        assert!(P::host_t(&out.x).is_empty() && P::host_r(&out.s).is_empty());
        assert_eq!(host_nd(&out.rank), vec![0], "n=0 nonfinite B rank");
        let r = P::host_r(&out.residuals);
        assert_eq!(r.len(), k, "n=0 nonfinite B residual length");
        assert!(!r[0].is_finite() && !r[1].is_finite(), "n=0 nonfinite-B columns propagate: {r:?}");
        let want_finite: f64 = (0..m).map(|i| (0.5 + 0.1 * i as f64).powi(2)).sum();
        let tol = if P::LABEL.contains("64") { 1e-12 } else { 1e-4 };
        assert!(
            (r[2] - want_finite).abs() <= tol * want_finite,
            "n=0 finite column residual got={} want={want_finite}",
            r[2]
        );
        let bv_data: Vec<C> =
            (0..m).map(|i| if i == 0 { (f64::NAN, 0.0) } else { (0.5 + 0.1 * i as f64, 0.0) }).collect();
        let bv = P::upload(&bv_data, &[m], order, &dev);
        let plan_v = lstsq_plan(&[m, n], &[m], order, "lstsq").unwrap();
        let out_v = P::run(a.view().into(), bv.view().into(), None)
            .unwrap_or_else(|e| panic!("n=0 vector nonfinite B must not call GESVD: {e}"));
        assert!(shape_ok(&out_v, &plan_v, order), "n=0 vector nonfinite B shapes");
        assert!(P::host_t(&out_v.x).is_empty() && P::host_r(&out_v.s).is_empty());
        assert_eq!(host_nd(&out_v.rank), vec![0], "n=0 vector nonfinite B rank");
        let rv = P::host_r(&out_v.residuals);
        assert_eq!(rv.len(), 1, "n=0 vector nonfinite B residual scalar");
        assert!(!rv[0].is_finite(), "n=0 vector nonfinite B residual nonfinite: {rv:?}");
        // empty batch [0]: no slice reaches GESVD
        let (m, n) = (4usize, 4usize);
        let batch_shapes = |inner_a: &[usize], inner_b: &[usize]| match order {
            RowMajor => ([&[0][..], inner_a].concat(), [&[0][..], inner_b].concat()),
            ColMajor => ([inner_a, &[0][..]].concat(), [inner_b, &[0][..]].concat()),
        };
        for (label, shape_a, shape_b) in [
            {
                let (sa, sb) = batch_shapes(&[m, n], &[m, 2]);
                ("empty-batch", sa, sb)
            },
            {
                let (sa, sb) = batch_shapes(&[m, n], &[m]);
                ("empty-batch-vec", sa, sb)
            },
        ] {
            let a = P::upload(&[], &shape_a, order, &dev);
            let b = P::upload(&[], &shape_b, order, &dev);
            let out = P::run(a.view().into(), b.view().into(), None)
                .unwrap_or_else(|e| panic!("{label} must not call GESVD: {e}"));
            let plan = lstsq_plan(&shape_a, &shape_b, order, "lstsq").unwrap();
            assert!(shape_ok(&out, &plan, order), "{label} shapes");
            assert!(host_nd(&out.x).is_empty() && host_nd(&out.s).is_empty());
            assert!(host_nd(&out.rank).is_empty());
        }
        // non-zero m,n with k = 0: GESVD does run, so the default device serves it
        let dev0 = default_dev(order);
        let a = P::upload(&[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)], &[2, 2], order, &dev0);
        let b = P::upload(&[], &[2, 0], order, &dev0);
        let out = P::run(a.view().into(), b.view().into(), None).expect("k=0 full rank");
        assert_eq!(out.x.shape(), &[2, 0]);
        assert_eq!(host_nd(&out.rank), vec![2]);
        assert_eq!(P::host_r(&out.s).len(), 2);
        assert!(P::host_r(&out.residuals).is_empty());
    }
}

#[test]
fn zero_size_and_empty_batch_no_gesvd() {
    require_device!();
    zero_size_witness::<F32Probe>();
    zero_size_witness::<C32Probe>();
    zero_size_witness::<F64Probe>();
    zero_size_witness::<C64Probe>();
}

/* #region ownership, in-place routes and nonfinite controls */

fn upload2_f32(data: &[f32], m: usize, n: usize, order: FlagOrder, dev: &DeviceCuda) -> Tensor<f32, DeviceCuda, Ix2> {
    let t = rt::asarray((data.to_vec(), [m, n].c(), dev)).into_dim::<Ix2>();
    match order {
        RowMajor => t,
        ColMajor => t.into_contig(ColMajor),
    }
}

fn matrix_f32(m: usize, n: usize, seed: usize) -> Vec<f32> {
    (0..m * n)
        .map(|j| {
            let v = ((j * 7 + seed * 13 + 3) % 23) as f64 / 11.5 - 1.0;
            let diag = if j / n == j % n { 1.5 } else { 0.0 };
            (v * 0.3 + diag) as f32
        })
        .collect()
}

fn raw_host<T: CudaDType, D: DimAPI>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T> {
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).unwrap()
}

/// A padded `m x n` f32 tensor with `ld` in `order`; the non-logical cells hold
/// the sentinel `-98765.43`.
fn make_padded_f32(
    data: &[f32],
    m: usize,
    n: usize,
    order: FlagOrder,
    ld: usize,
    dev: &DeviceCuda,
) -> Tensor<f32, DeviceCuda, Ix2> {
    const SENTINEL: f32 = -98765.43;
    let (strides, len): (Vec<isize>, usize) = match order {
        RowMajor => (vec![ld as isize, 1], (m - 1) * ld + n),
        ColMajor => (vec![1, ld as isize], (n - 1) * ld + m),
    };
    let mut raw = vec![SENTINEL; len];
    for i in 0..m {
        for j in 0..n {
            let off = match order {
                RowMajor => i * ld + j,
                ColMajor => j * ld + i,
            };
            raw[off] = data[i * n + j];
        }
    }
    let layout = Layout::<IxD>::new(vec![m, n], strides, 0).unwrap();
    rt::asarray((raw, layout, dev)).into_dim::<Ix2>()
}

/// The same logical tall input is destroyed in place when it is mutable and in
/// the device order (the padded sentinel region untouched); a wide mutable `a`,
/// an off-order `a`, an immutable `a` and a broadcast `a` are left untouched;
/// `b` is only read; owned input is consumed by move.
#[test]
fn ownership_and_inplace_routes() {
    require_device!();
    let (m, n, k) = (8usize, 4usize, 2usize);
    let a_data = matrix_f32(m, n, 1);
    let b_data = matrix_f32(m, k, 2);
    let (mw, nw) = (4usize, 8usize);
    let a_wide_data = matrix_f32(mw, nw, 3);
    let b_wide_data = matrix_f32(mw, k, 4);

    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        let b = upload2_f32(&b_data, m, k, order, &dev);
        let b_before = host_nd(&b);
        let a_ref = upload2_f32(&a_data, m, n, order, &dev);
        let ref_out = rt::linalg::lstsq_f((a_ref.view(), b.view())).unwrap();
        let x_ref = host_nd(&ref_out.x);
        let check_x = |a: &Tensor<f32, DeviceCuda, Ix2>, at: &str| {
            let out = rt::linalg::lstsq_f((a.view(), b.view())).unwrap();
            let x = host_nd(&out.x);
            assert!(
                rel_err(
                    &x.iter().map(|v| (*v as f64, 0.0)).collect::<Vec<_>>(),
                    &x_ref.iter().map(|v| (*v as f64, 0.0)).collect::<Vec<_>>()
                ) <= 1e-5,
                "{at}, {order:?}"
            );
            assert_eq!(host_nd(&b), b_before, "b untouched, {at}, {order:?}");
        };

        // tall in-order padded mutable: logical region destroyed, padding untouched
        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        let mut a_padded = make_padded_f32(&a_data, m, n, order, ld, &dev);
        let raw_before = raw_host(&a_padded);
        let logical_offsets: Vec<usize> = (0..m * n)
            .map(|c| {
                let (i, j) = (c / n, c % n);
                match order {
                    RowMajor => i * ld + j,
                    ColMajor => j * ld + i,
                }
            })
            .collect();
        let out = rt::linalg::lstsq_f((a_padded.view_mut(), b.view())).unwrap();
        let x = host_nd(&out.x);
        assert!(
            rel_err(
                &x.iter().map(|v| (*v as f64, 0.0)).collect::<Vec<_>>(),
                &x_ref.iter().map(|v| (*v as f64, 0.0)).collect::<Vec<_>>()
            ) <= 1e-5,
            "padded x, {order:?}"
        );
        assert_eq!(host_nd(&b), b_before, "padded b untouched, {order:?}");
        let raw_after = raw_host(&a_padded);
        let destroyed =
            logical_offsets.iter().filter(|&&off| raw_after[off].to_bits() != raw_before[off].to_bits()).count();
        assert!(destroyed > 0, "tall in-order mutable a must be factored in place, {order:?}");
        for (idx, val) in raw_after.iter().enumerate() {
            if !logical_offsets.contains(&idx) {
                assert_eq!(val.to_bits(), (-98765.43f32).to_bits(), "padding cell {idx} untouched, {order:?}");
            }
        }

        // off-order mutable and immutable views are copied; caller's data untouched
        let other = match order {
            RowMajor => ColMajor,
            ColMajor => RowMajor,
        };
        let a_off = upload2_f32(&a_data, m, n, other, &dev);
        let a_off_before = raw_host(&a_off);
        check_x(&a_off, "off-order mutable a");
        assert_eq!(raw_host(&a_off), a_off_before, "off-order mutable a untouched, {order:?}");
        let a_imm = upload2_f32(&a_data, m, n, order, &dev);
        let a_imm_before = raw_host(&a_imm);
        check_x(&a_imm, "immutable a");
        assert_eq!(raw_host(&a_imm), a_imm_before, "immutable a untouched, {order:?}");

        // owned tall in-order input is consumed by the call (moved); the result matches
        let a_owned = upload2_f32(&a_data, m, n, order, &dev);
        let out = rt::linalg::lstsq_f((a_owned, b.view())).unwrap();
        assert!(
            rel_err(
                &host_nd(&out.x).iter().map(|v| (*v as f64, 0.0)).collect::<Vec<_>>(),
                &x_ref.iter().map(|v| (*v as f64, 0.0)).collect::<Vec<_>>()
            ) <= 1e-5,
            "owned a, {order:?}"
        );

        // broadcast a (batch smaller than the plan) cannot be consumed
        let a_b_shape = match order {
            RowMajor => vec![1, m, n],
            ColMajor => vec![m, n, 1],
        };
        let b_b_shape = match order {
            RowMajor => vec![2, m, k],
            ColMajor => vec![m, k, 2],
        };
        let a_b_flat: Vec<f32> = a_data.clone();
        let b_b_flat: Vec<f32> = [b_data.clone(), b_data.clone()].concat();
        let mut a_b = rt::asarray((a_b_flat, a_b_shape, &dev)).into_dim::<IxD>();
        let b_b = rt::asarray((b_b_flat, b_b_shape, &dev)).into_dim::<IxD>();
        let a_b_before = raw_host(&a_b);
        let out = rt::linalg::lstsq_f((a_b.view_mut(), b_b.view())).unwrap();
        assert_eq!(raw_host(&a_b), a_b_before, "broadcast a untouched, {order:?}");
        assert_eq!(host_nd(&out.x).len(), 2 * n * k, "broadcast x size, {order:?}");

        // wide mutable a (in-order, padded and off-order) stays untouched
        let mut in_ord = upload2_f32(&a_wide_data, mw, nw, order, &dev);
        let ld = match order {
            RowMajor => nw + 3,
            ColMajor => mw + 3,
        };
        let mut padded = make_padded_f32(&a_wide_data, mw, nw, order, ld, &dev);
        let mut off = upload2_f32(&a_wide_data, mw, nw, other, &dev);
        let b_wide = upload2_f32(&b_wide_data, mw, k, order, &dev);
        let b_wide_before = host_nd(&b_wide);
        let before_in = raw_host(&in_ord);
        let before_pad = raw_host(&padded);
        let before_off = raw_host(&off);
        let out_in = rt::linalg::lstsq_f((in_ord.view_mut(), b_wide.view())).unwrap();
        let out_pad = rt::linalg::lstsq_f((padded.view_mut(), b_wide.view())).unwrap();
        let out_off = rt::linalg::lstsq_f((off.view_mut(), b_wide.view())).unwrap();
        assert_eq!(raw_host(&in_ord), before_in, "wide in-order mutable a untouched, {order:?}");
        assert_eq!(raw_host(&padded), before_pad, "wide padded mutable a untouched, {order:?}");
        assert_eq!(raw_host(&off), before_off, "wide off-order mutable a untouched, {order:?}");
        assert_eq!(host_nd(&b_wide), b_wide_before, "wide b untouched, {order:?}");
        assert_eq!(out_in.x.shape(), &[nw, k]);
        assert_eq!(host_nd(&out_in.rank), vec![mw]);
        assert_eq!(host_nd(&out_pad.rank), vec![mw]);
        assert_eq!(host_nd(&out_off.rank), vec![mw]);
        assert!(host_nd(&out_in.residuals).is_empty(), "wide residual empty");
    }
}

/// `a` nonfinite: default safe-NaN/rank-0 result (and a poison record when the
/// toolkit reports nonzero info), with `linalg_check_info` raising a `Lapack
/// GESVD` message naming the slice; the `info = 0` invalid-`S` guard and the
/// GESVD info path are both accepted, and the path is consistent between the
/// default and checked calls.
#[test]
fn nonfinite_a_default_and_checked_paths() {
    require_device!();
    let mut guard_cases = 0usize;
    let mut info_cases = 0usize;
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        let dev_ci = dev_with(order, |f| f.linalg_check_info = true);
        for bad in [f32::NAN, f32::INFINITY] {
            for (m, n, is_vec) in
                [(8usize, 4usize, false), (4usize, 8usize, false), (2usize, 2usize, false), (2usize, 2usize, true)]
            {
                let k = if is_vec { 1 } else { 2 };
                let mut a_data = matrix_f32(m, n, 5);
                a_data[0] = bad;
                let b_data = matrix_f32(m, k, 6);
                let b_shape = if is_vec { vec![m] } else { vec![m, k] };
                let plan = lstsq_plan(&[m, n], &b_shape, order, "lstsq").unwrap();
                let b = match is_vec {
                    true => rt::asarray((b_data.clone(), [m].c(), &dev)).into_dim::<IxD>(),
                    false => upload2_f32(&b_data, m, k, order, &dev).into_dim::<IxD>(),
                };
                let b_before = host_nd(&b);
                let mut a = upload2_f32(&a_data, m, n, order, &dev).into_dim::<IxD>();
                let out = rt::linalg::lstsq_f((a.view_mut(), b.view()))
                    .unwrap_or_else(|e| panic!("nonfinite A ({bad}) default must be safe, {m}x{n} {order:?}: {e}"));
                assert!(shape_ok_fields(&out.x, &out.s, &out.rank, &out.residuals, &plan, order), "nonfinite A shapes");
                assert_eq!(host_nd(&out.rank), vec![0], "nonfinite A rank 0");
                let x = host_nd(&out.x);
                assert!(!x.is_empty() && x.iter().all(|v| v.is_nan()), "nonfinite A x all NaN: {x:?}");
                let s = host_nd(&out.s);
                assert_eq!(s.len(), m.min(n), "nonfinite A s length");
                assert!(s.iter().all(|v| !v.is_finite()), "nonfinite A s nonfinite: {s:?}");
                let res = host_nd(&out.residuals);
                if m > n {
                    assert!(!res.is_empty() && res.iter().all(|v| v.is_nan()), "nonfinite A residual NaN");
                } else {
                    assert!(res.is_empty(), "nonfinite A residual empty for m<=n");
                }
                assert_eq!(host_nd(&b), b_before, "nonfinite A b unchanged");
                let poison = poisoned_f(&dev).unwrap();
                let path = match &poison {
                    Some(p) => {
                        assert_eq!(p.routine, "Lapack GESVD", "poison routine");
                        assert_eq!(p.slice, 0, "poison slice");
                        assert_ne!(p.info, 0, "poison info nonzero");
                        info_cases += 1;
                        "gesvd-info"
                    },
                    None => {
                        guard_cases += 1;
                        "guard-info0"
                    },
                };
                // checked: whatever path fired under default also fires under check_info
                let mut a_c = upload2_f32(&a_data, m, n, order, &dev_ci).into_dim::<IxD>();
                let b_c = match is_vec {
                    true => rt::asarray((b_data.clone(), [m].c(), &dev_ci)).into_dim::<IxD>(),
                    false => upload2_f32(&b_data, m, k, order, &dev_ci).into_dim::<IxD>(),
                };
                let msg = err_msg(rt::linalg::lstsq_f((a_c.view_mut(), b_c.view())));
                assert!(msg.contains("Lapack GESVD"), "checked message names GESVD: {msg}");
                assert!(msg.contains("slice 0"), "checked message names slice 0: {msg}");
                assert!(msg.contains("info = "), "checked message carries info: {msg}");
                let is_guard_msg = msg.contains("invalid singular values") && msg.contains("info = 0)");
                let is_info_msg = msg.contains("failed at slice 0") && !msg.contains("info = 0)");
                assert!(is_guard_msg ^ is_info_msg, "checked message path: {msg}");
                assert_eq!(is_guard_msg, path == "guard-info0", "default/checked path consistency: {path} vs {msg}");
                assert!(poisoned_f(&dev_ci).unwrap().is_none(), "checked path records no poison");
            }
        }
        // k = 0 with nonfinite A: GESVD still runs even with no right-hand
        // sides; default is safe (rank 0, empty x/residual), checked raises.
        for bad in [f32::NAN, f32::INFINITY] {
            let (m, n) = (4usize, 4usize);
            let mut a_data = matrix_f32(m, n, 15);
            a_data[0] = bad;
            let plan = lstsq_plan(&[m, n], &[m, 0], order, "lstsq").unwrap();
            let mut a = upload2_f32(&a_data, m, n, order, &dev);
            let b: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([m, 0], &dev)).unwrap().into_dim::<Ix2>();
            let b_before = host_nd(&b);
            let out = rt::linalg::lstsq_f((a.view_mut(), b.view()))
                .unwrap_or_else(|e| panic!("k=0 nonfinite A ({bad}) default must be safe, {order:?}: {e}"));
            assert!(shape_ok_fields(&out.x, &out.s, &out.rank, &out.residuals, &plan, order), "k=0 nonfinite A shapes");
            assert_eq!(host_nd(&out.rank), vec![0], "k=0 nonfinite A rank 0");
            assert!(
                host_nd(&out.x).is_empty() && host_nd(&out.residuals).is_empty(),
                "k=0 nonfinite A empty x/residual"
            );
            let s = host_nd(&out.s);
            assert_eq!(s.len(), n, "k=0 nonfinite A s length");
            assert!(s.iter().all(|v| !v.is_finite()), "k=0 nonfinite A s nonfinite: {s:?}");
            assert_eq!(host_nd(&b), b_before, "k=0 nonfinite A b unchanged");
            let poison = poisoned_f(&dev).unwrap();
            let path = match &poison {
                Some(p) => {
                    assert_eq!(p.routine, "Lapack GESVD", "k=0 poison routine");
                    assert_eq!(p.slice, 0, "k=0 poison slice");
                    assert_ne!(p.info, 0, "k=0 poison info nonzero");
                    info_cases += 1;
                    "gesvd-info"
                },
                None => {
                    guard_cases += 1;
                    "guard-info0"
                },
            };
            let mut a_c = upload2_f32(&a_data, m, n, order, &dev_ci);
            let b_c: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([m, 0], &dev_ci)).unwrap().into_dim::<Ix2>();
            let msg = err_msg(rt::linalg::lstsq_f((a_c.view_mut(), b_c.view())));
            assert!(
                msg.contains("Lapack GESVD") && msg.contains("slice 0") && msg.contains("info = "),
                "k=0 checked message: {msg}"
            );
            let is_guard_msg = msg.contains("invalid singular values") && msg.contains("info = 0)");
            let is_info_msg = msg.contains("failed at slice 0") && !msg.contains("info = 0)");
            assert!(is_guard_msg ^ is_info_msg, "k=0 checked message path: {msg}");
            assert_eq!(is_guard_msg, path == "guard-info0", "k=0 path consistency: {path} vs {msg}");
            assert!(poisoned_f(&dev_ci).unwrap().is_none(), "k=0 checked records no poison");
        }
    }
    eprintln!("nonfinite A paths on this run: guard={guard_cases} gesvd-info={info_cases}");
}

/// finite `A` with nonfinite `B`: GESVD succeeds, the arithmetic propagates NaN,
/// the rank comes from the finite `S`, and `linalg_check_info` does not raise.
#[test]
fn nonfinite_b_propagates_without_raising() {
    require_device!();
    let (m, n, k) = (8usize, 4usize, 2usize);
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        let dev_ci = dev_with(order, |f| f.linalg_check_info = true);
        let a_data = matrix_f32(m, n, 7);
        let mut b_data = matrix_f32(m, k, 8);
        b_data[0] = f32::NAN;
        for (tag, d) in [("default", &dev), ("checked", &dev_ci)] {
            let a = upload2_f32(&a_data, m, n, order, d);
            let b = upload2_f32(&b_data, m, k, order, d);
            let b_before = host_nd(&b);
            let out = rt::linalg::lstsq_f((a.view(), b.view()))
                .unwrap_or_else(|e| panic!("nonfinite B must not raise ({tag}, {order:?}): {e}"));
            assert_eq!(host_nd(&out.rank), vec![n], "nonfinite B rank from finite S ({tag})");
            assert!(host_nd(&out.s).iter().all(|v| v.is_finite()), "nonfinite B s finite ({tag})");
            let x = host_nd(&out.x);
            // Column 0 carries the NaN; column 1 is unaffected and stays finite.
            for j in 0..n {
                for q in 0..k {
                    let v = x[j * k + q];
                    if q == 0 {
                        assert!(v.is_nan(), "nonfinite B x col0 NaN ({tag}, {order:?}): {x:?}");
                    } else {
                        assert!(v.is_finite(), "nonfinite B x col1 finite ({tag}, {order:?}): {x:?}");
                    }
                }
            }
            let res = host_nd(&out.residuals);
            assert!(res[0].is_nan(), "nonfinite B residual col0 NaN ({tag})");
            assert!(res[1].is_finite() && res[1] >= 0.0, "nonfinite B residual col1 finite ({tag})");
            assert!(same_f32_bits(&host_nd(&b), &b_before), "nonfinite B b unchanged ({tag})");
            assert!(poisoned_f(d).unwrap().is_none(), "nonfinite B leaves no poison ({tag})");
        }
        // vector B with a nonfinite entry propagates to the whole solution
        for (tag, d) in [("default", &dev), ("checked", &dev_ci)] {
            let mut bv_data = matrix_f32(m, 1, 8);
            bv_data[0] = f32::NAN;
            let a = upload2_f32(&a_data, m, n, order, d);
            let bv = rt::asarray((bv_data, [m].c(), d)).into_dim::<Ix1>();
            let bv_before = host_nd(&bv);
            let out = rt::linalg::lstsq_f((a.view(), bv.view()))
                .unwrap_or_else(|e| panic!("nonfinite vector B must not raise ({tag}, {order:?}): {e}"));
            assert_eq!(host_nd(&out.rank), vec![n], "nonfinite vector B rank ({tag})");
            assert!(host_nd(&out.s).iter().all(|v| v.is_finite()), "nonfinite vector B s finite ({tag})");
            assert!(host_nd(&out.x).iter().all(|v| v.is_nan()), "nonfinite vector B x NaN ({tag})");
            let res = host_nd(&out.residuals);
            assert_eq!(res.len(), 1, "vector residual scalar");
            assert!(res[0].is_nan(), "nonfinite vector B residual NaN ({tag})");
            assert!(same_f32_bits(&host_nd(&bv), &bv_before), "nonfinite vector B unchanged ({tag})");
            assert!(poisoned_f(d).unwrap().is_none(), "nonfinite vector B leaves no poison ({tag})");
        }
    }
}

/// A diagonal finite `A` with the given rank: singular values `1, 0.8, ...`
/// for the retained entries, zeros beyond.
fn nonfinite_diag_a(m: usize, n: usize, rank: usize) -> Vec<C> {
    let mut a = vec![(0.0, 0.0); m * n];
    for j in 0..rank.min(m).min(n) {
        a[j * n + j] = (1.0 - 0.2 * j as f64, 0.0);
    }
    a
}

fn assert_finite_descending_s<P: Probe>(out: &Out<P::T, P::R>, m: usize, n: usize, label: &str) {
    let s = P::host_r(&out.s);
    assert_eq!(s.len(), m.min(n), "{label}: S length");
    assert!(s.iter().all(|v| v.is_finite() && *v >= 0.0), "{label}: S finite nonnegative: {s:?}");
    assert!(s.windows(2).all(|w| w[0] >= w[1]), "{label}: S nonincreasing: {s:?}");
}

/// Nonfinite-`B` breadth with finite `A`: NaN/Inf/mixed columns across tall
/// full-rank/rank-deficient/rank-0, wide, square, vector and `n=0` shapes,
/// under both the default and `linalg_check_info` flags. GESVD never sees `B`,
/// so the call stays `Ok`, `S` and the rank are finite/valid, and only the
/// affected columns propagate; finite columns match a finite-only reference.
fn nonfinite_b_breadth<P: Probe>(order: FlagOrder) {
    let dev = default_dev(order);
    let dev_ci = dev_with(order, |f| f.linalg_check_info = true);
    let tol = if P::LABEL.contains("64") { 1e-12 } else { 1e-4 };
    let x_tol = if P::LABEL.contains("64") { 1e-10 } else { 1e-4 };
    for (tag, d) in [("default", &dev), ("checked", &dev_ci)] {
        // 1. Tall full-rank, 3 RHS columns: NaN, Inf and a finite column that must match the
        //    finite-only reference.
        let (m, n, k) = (8usize, 4usize, 3usize);
        let a = P::upload(&nonfinite_diag_a(m, n, 4), &[m, n], order, d);
        let mut b_data = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_data[i * k] = (f64::NAN, 0.0);
            b_data[i * k + 1] = (f64::INFINITY, 0.0);
            b_data[i * k + 2] = (0.5 + 0.1 * i as f64, if P::IS_COMPLEX { 0.2 } else { 0.0 });
        }
        let b = P::upload(&b_data, &[m, k], order, d);
        let out = P::run(a.view().into(), b.view().into(), None)
            .unwrap_or_else(|e| panic!("nonfinite B tall must not raise ({tag}, {order:?}): {e}"));
        assert_eq!(host_nd(&out.rank), vec![n], "nonfinite B tall rank ({tag})");
        assert_finite_descending_s::<P>(&out, m, n, &format!("tall {tag}"));
        let x = P::host_t(&out.x);
        for j in 0..n {
            assert!(!x[j * k].0.is_finite() || !x[j * k].1.is_finite(), "tall x col0 nonfinite ({tag})");
            assert!(!x[j * k + 1].0.is_finite() || !x[j * k + 1].1.is_finite(), "tall x col1 nonfinite ({tag})");
            assert!(x[j * k + 2].0.is_finite() && x[j * k + 2].1.is_finite(), "tall x col2 finite ({tag})");
        }
        let res = P::host_r(&out.residuals);
        assert_eq!(res.len(), k, "tall residual length ({tag})");
        assert!(!res[0].is_finite() && !res[1].is_finite(), "tall nonfinite residual columns ({tag}): {res:?}");
        assert!(res[2].is_finite() && res[2] >= 0.0, "tall finite residual column ({tag}): {res:?}");
        let mut b_ref_data = b_data.clone();
        for i in 0..m {
            b_ref_data[i * k] = (0.0, 0.0);
            b_ref_data[i * k + 1] = (0.0, 0.0);
        }
        let b_ref = P::upload(&b_ref_data, &[m, k], order, d);
        let out_ref = P::run(a.view().into(), b_ref.view().into(), None).unwrap();
        let x_ref = P::host_t(&out_ref.x);
        let x_col: Vec<C> = (0..n).map(|j| x[j * k + 2]).collect();
        let x_ref_col: Vec<C> = (0..n).map(|j| x_ref[j * k + 2]).collect();
        assert!(
            rel_err(&x_col, &x_ref_col) <= x_tol,
            "tall finite column matches reference ({tag}): got={x_col:?} ref={x_ref_col:?}"
        );
        let res_ref = P::host_r(&out_ref.residuals);
        assert!(
            (res[2] - res_ref[2]).abs() <= tol * res_ref[2].abs().max(1.0),
            "tall finite residual matches reference ({tag}): got={} ref={}",
            res[2],
            res_ref[2]
        );
        assert!(poisoned_f(d).unwrap().is_none(), "tall nonfinite B records no poison ({tag})");

        // 2. Tall rank-deficient (rank 1 < n): x propagates per column and the tall residual is NaN
        //    by the rank-deficient rule.
        let (m, n, k) = (8usize, 4usize, 2usize);
        let a = P::upload(&nonfinite_diag_a(m, n, 1), &[m, n], order, d);
        let mut b_data = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_data[i * k] = (f64::NAN, 0.0);
            b_data[i * k + 1] = (0.5 + 0.1 * i as f64, 0.0);
        }
        let b = P::upload(&b_data, &[m, k], order, d);
        let out = P::run(a.view().into(), b.view().into(), None).unwrap();
        assert_eq!(host_nd(&out.rank), vec![1], "nonfinite B rank-def rank ({tag})");
        assert_finite_descending_s::<P>(&out, m, n, &format!("rank-def {tag}"));
        let x = P::host_t(&out.x);
        for j in 0..n {
            assert!(!x[j * k].0.is_finite() || !x[j * k].1.is_finite(), "rank-def x col0 nonfinite ({tag})");
            assert!(x[j * k + 1].0.is_finite() && x[j * k + 1].1.is_finite(), "rank-def x col1 finite ({tag})");
        }
        let res = P::host_r(&out.residuals);
        assert_eq!(res.len(), k, "rank-def residual length ({tag})");
        assert!(res.iter().all(|v| v.is_nan()), "rank-def residual NaN ({tag}): {res:?}");
        assert!(poisoned_f(d).unwrap().is_none(), "rank-def nonfinite B records no poison ({tag})");

        // 3. Zero A (rank 0): nonfinite B leaves finite zero x and NaN tall residual.
        let a = P::upload(&vec![(0.0, 0.0); m * n], &[m, n], order, d);
        let mut b_data = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_data[i * k] = (f64::NAN, 0.0);
            b_data[i * k + 1] = (f64::INFINITY, 0.0);
        }
        let b = P::upload(&b_data, &[m, k], order, d);
        let out = P::run(a.view().into(), b.view().into(), None).unwrap();
        assert_eq!(host_nd(&out.rank), vec![0], "rank-0 nonfinite B rank ({tag})");
        assert_finite_descending_s::<P>(&out, m, n, &format!("rank-0 {tag}"));
        assert!(P::host_t(&out.x).iter().all(|v| v.0 == 0.0 && v.1 == 0.0), "rank-0 x is finite zero ({tag})");
        let res = P::host_r(&out.residuals);
        assert_eq!(res.len(), k, "rank-0 residual length ({tag})");
        assert!(res.iter().all(|v| v.is_nan()), "rank-0 tall residual NaN ({tag}): {res:?}");
        assert!(poisoned_f(d).unwrap().is_none(), "rank-0 nonfinite B records no poison ({tag})");

        // 4. Wide and square: GESVD runs on finite A, residual is empty, and nonfinite RHS columns
        //    propagate while finite columns stay finite.
        let (m, n, k) = (4usize, 8usize, 2usize);
        let a = P::upload(&nonfinite_diag_a(m, n, 4), &[m, n], order, d);
        let mut b_data = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_data[i * k] = (f64::NAN, 0.0);
            b_data[i * k + 1] = (0.5 + 0.1 * i as f64, 0.0);
        }
        let b = P::upload(&b_data, &[m, k], order, d);
        let out = P::run(a.view().into(), b.view().into(), None).unwrap();
        assert_eq!(host_nd(&out.rank), vec![m], "wide nonfinite B rank ({tag})");
        assert_finite_descending_s::<P>(&out, m, n, &format!("wide {tag}"));
        let x = P::host_t(&out.x);
        for j in 0..n {
            assert!(!x[j * k].0.is_finite() || !x[j * k].1.is_finite(), "wide x col0 nonfinite ({tag})");
            assert!(x[j * k + 1].0.is_finite() && x[j * k + 1].1.is_finite(), "wide x col1 finite ({tag})");
        }
        assert!(P::host_r(&out.residuals).is_empty(), "wide residual empty ({tag})");
        assert!(poisoned_f(d).unwrap().is_none(), "wide nonfinite B records no poison ({tag})");

        let (m, n, k) = (4usize, 4usize, 2usize);
        let a = P::upload(&nonfinite_diag_a(m, n, 4), &[m, n], order, d);
        let mut b_data = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_data[i * k] = (f64::INFINITY, 0.0);
            b_data[i * k + 1] = (0.5 + 0.1 * i as f64, 0.0);
        }
        let b = P::upload(&b_data, &[m, k], order, d);
        let out = P::run(a.view().into(), b.view().into(), None).unwrap();
        assert_eq!(host_nd(&out.rank), vec![n], "square nonfinite B rank ({tag})");
        assert_finite_descending_s::<P>(&out, m, n, &format!("square {tag}"));
        let x = P::host_t(&out.x);
        for j in 0..n {
            assert!(!x[j * k].0.is_finite() || !x[j * k].1.is_finite(), "square x col0 nonfinite ({tag})");
            assert!(x[j * k + 1].0.is_finite() && x[j * k + 1].1.is_finite(), "square x col1 finite ({tag})");
        }
        assert!(P::host_r(&out.residuals).is_empty(), "square residual empty ({tag})");
        assert!(poisoned_f(d).unwrap().is_none(), "square nonfinite B records no poison ({tag})");

        // 5. Vector B with an Inf entry on a tall full-rank system: x[0] and the scalar residual
        //    are nonfinite; the remaining x entries stay finite.
        let (m, n) = (8usize, 4usize);
        let a = P::upload(&nonfinite_diag_a(m, n, 4), &[m, n], order, d);
        let bv_data: Vec<C> =
            (0..m).map(|i| if i == 0 { (f64::INFINITY, 0.0) } else { (0.5 + 0.1 * i as f64, 0.0) }).collect();
        let bv = P::upload(&bv_data, &[m], order, d);
        let out = P::run(a.view().into(), bv.view().into(), None).unwrap();
        assert_eq!(host_nd(&out.rank), vec![n], "vector nonfinite B rank ({tag})");
        assert_finite_descending_s::<P>(&out, m, n, &format!("vector {tag}"));
        let x = P::host_t(&out.x);
        assert_eq!(x.len(), n, "vector x length ({tag})");
        assert!(!x[0].0.is_finite() || !x[0].1.is_finite(), "vector x[0] nonfinite ({tag})");
        assert!(
            x.iter().all(|v| !v.0.is_finite() || !v.1.is_finite()),
            "vector x nonfinite on the affected RHS ({tag}): {x:?}"
        );
        let res = P::host_r(&out.residuals);
        assert_eq!(res.len(), 1, "vector residual scalar ({tag})");
        assert!(!res[0].is_finite(), "vector residual nonfinite ({tag}): {res:?}");
        assert!(poisoned_f(d).unwrap().is_none(), "vector nonfinite B records no poison ({tag})");

        // 6. n = 0 < m: no GESVD, residual sums propagate nonfinite B per column and keep the
        //    finite column's sum.
        let (m, n, k) = (8usize, 0usize, 3usize);
        let a = P::upload(&[], &[m, n], order, d);
        let mut b_data = vec![(0.0, 0.0); m * k];
        for i in 0..m {
            b_data[i * k] = (f64::NAN, 0.0);
            b_data[i * k + 1] = (f64::INFINITY, 0.0);
            b_data[i * k + 2] = (0.5 + 0.1 * i as f64, 0.0);
        }
        let b = P::upload(&b_data, &[m, k], order, d);
        let out = P::run(a.view().into(), b.view().into(), None)
            .unwrap_or_else(|e| panic!("n=0 nonfinite B must not raise ({tag}, {order:?}): {e}"));
        assert_eq!(host_nd(&out.rank), vec![0], "n=0 nonfinite B rank ({tag})");
        assert!(P::host_t(&out.x).is_empty() && P::host_r(&out.s).is_empty(), "n=0 x/s empty ({tag})");
        let res = P::host_r(&out.residuals);
        assert_eq!(res.len(), k, "n=0 residual length ({tag})");
        assert!(!res[0].is_finite() && !res[1].is_finite(), "n=0 nonfinite columns ({tag}): {res:?}");
        let want_finite: f64 = (0..m).map(|i| (0.5 + 0.1 * i as f64).powi(2)).sum();
        assert!(
            (res[2] - want_finite).abs() <= tol * want_finite,
            "n=0 finite column ({tag}): got={} want={want_finite}",
            res[2]
        );
        assert!(poisoned_f(d).unwrap().is_none(), "n=0 nonfinite B records no poison ({tag})");
    }
}

#[test]
fn nonfinite_b_breadth_cells() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        nonfinite_b_breadth::<F32Probe>(order);
        nonfinite_b_breadth::<C32Probe>(order);
        nonfinite_b_breadth::<F64Probe>(order);
        nonfinite_b_breadth::<C64Probe>(order);
    }
}

/// NaN `rcond` is rejected before any GESVD call: under a witness device whose
/// `Emulated` + `verify_compute` rules would refuse GESVD, the error is the
/// argument check, `a` and `b` stay untouched, and no poison is recorded.
#[test]
fn nan_rcond_rejected_before_gesvd() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let dev = dev_with(order, |f| {
            let rules = [ComputeRule::for_dtype_f::<f32>(ComputePolicy::Emulated).unwrap()];
            f.compute_fallback = rules.to_vec();
            f.verify_compute = true;
            f.linalg_check_info = true;
        });
        let (m, n, k) = (8usize, 4usize, 2usize);
        let a_data = matrix_f32(m, n, 9);
        let b_data = matrix_f32(m, k, 10);
        let mut a = upload2_f32(&a_data, m, n, order, &dev);
        let b = upload2_f32(&b_data, m, k, order, &dev);
        let a_before = raw_host(&a);
        let b_before = host_nd(&b);
        let msg = err_msg(rt::linalg::lstsq_f((a.view_mut(), b.view(), f32::NAN)));
        assert!(msg.contains("rcond must not be NaN"), "NaN rcond message: {msg}");
        assert!(msg.contains("InvalidValue"), "NaN rcond error kind: {msg}");
        assert!(!msg.contains("gesvd") && !msg.contains("verify_compute"), "must precede GESVD: {msg}");
        assert_eq!(raw_host(&a), a_before, "NaN rcond leaves a untouched");
        assert_eq!(host_nd(&b), b_before, "NaN rcond leaves b untouched");
        assert!(poisoned_f(&dev).unwrap().is_none(), "NaN rcond records no poison");
        // zero-size operands are checked after the rcond guard
        let az: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([0usize, 4], &dev)).unwrap().into_dim::<Ix2>();
        let bz: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([0usize, 2], &dev)).unwrap().into_dim::<Ix2>();
        let msg = err_msg(rt::linalg::lstsq_f((az.view(), bz.view(), f32::NAN)));
        assert!(msg.contains("rcond must not be NaN"), "NaN rcond on zero-size: {msg}");
    }
}

/// `with_slice_index` attributes the first failed slice to its batch index, both
/// in the default poison record and in the `linalg_check_info` error.
#[test]
fn entry_slice_attribution() {
    require_device!();
    let (m, n, k, batch) = (8usize, 4usize, 2usize, 3usize);
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        let dev_ci = dev_with(order, |f| f.linalg_check_info = true);
        let a_shape = match order {
            RowMajor => vec![batch, m, n],
            ColMajor => vec![m, n, batch],
        };
        let b_shape = match order {
            RowMajor => vec![batch, m, k],
            ColMajor => vec![m, k, batch],
        };
        // Pack slices contiguously in memory order: rows for RowMajor, columns
        // for ColMajor; the leading batch axis is the outer axis in both orders.
        let pack = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            let mut raw = vec![0f32; batch * rows * cols];
            for s in 0..batch {
                let slice = matrix_f32(rows, cols, seed + s);
                for i in 0..rows {
                    for j in 0..cols {
                        let off = match order {
                            RowMajor => s * rows * cols + i * cols + j,
                            ColMajor => s * rows * cols + j * rows + i,
                        };
                        raw[off] = slice[i * cols + j];
                    }
                }
            }
            raw
        };
        let mut a_flat = pack(m, n, 20);
        a_flat[m * n] = f32::NAN;
        let b_flat = pack(m, k, 30);
        let a = rt::asarray((a_flat.clone(), a_shape.clone(), &dev)).into_dim::<IxD>();
        let b = rt::asarray((b_flat.clone(), b_shape.clone(), &dev)).into_dim::<IxD>();
        let b_before = host_nd(&b);
        let out = rt::linalg::lstsq_f((a.view(), b.view())).expect("default batch returns safe NaN");
        assert_eq!(host_nd(&b), b_before, "batch b unchanged");
        let poison = poisoned_f(&dev).unwrap();
        let path = match &poison {
            Some(p) => {
                assert_eq!((p.routine, p.slice), ("Lapack GESVD", 1), "poison slice attribution");
                assert_ne!(p.info, 0);
                "gesvd-info"
            },
            None => "guard-info0",
        };
        // read per-slice rank and x through logical indexing in device order
        let rank_h = host_nd(&out.rank);
        let x_h = host_nd(&out.x);
        let res_h = host_nd(&out.residuals);
        for (s, &rank_s) in rank_h.iter().enumerate() {
            assert_eq!(rank_s, if s == 1 { 0 } else { n }, "rank slice {s}");
            let x_s = gather_batch(&x_h, &[n, k], batch, s, order);
            if s == 1 {
                assert!(x_s.iter().all(|v| v.is_nan()), "failed slice x NaN");
            } else {
                assert!(x_s.iter().all(|v| v.is_finite()), "good slice x finite");
            }
            let res_s = gather_batch(&res_h, &[k], batch, s, order);
            assert_eq!(res_s.len(), k);
            if s == 1 {
                assert!(res_s.iter().all(|v| v.is_nan()), "failed slice residual NaN");
            } else {
                assert!(res_s.iter().all(|v| v.is_finite() && *v >= 0.0), "good slice residual finite");
            }
        }
        // checked path names the same slice
        let b_c = rt::asarray((b_flat.clone(), b_shape.clone(), &dev_ci)).into_dim::<IxD>();
        let a_c_bad = rt::asarray((a_flat.clone(), a_shape, &dev_ci)).into_dim::<IxD>();
        let msg = err_msg(rt::linalg::lstsq_f((a_c_bad.view(), b_c.view())));
        assert!(msg.contains("Lapack GESVD"), "slice message names GESVD: {msg}");
        assert!(msg.contains("slice 1"), "slice message names slice 1: {msg}");
        assert!(msg.contains("info = "), "slice message carries info: {msg}");
        let is_guard_msg = msg.contains("invalid singular values") && msg.contains("info = 0)");
        assert_eq!(is_guard_msg, path == "guard-info0", "default/checked path consistency: {msg}");
        assert!(poisoned_f(&dev_ci).unwrap().is_none(), "checked batch records no poison");
    }
}

/* #endregion */

/// The allocation witness: a normal call returns exactly the four result
/// buffers (`x`, `s`, `rank`, `residuals`; wide/zero-size residual tensors are
/// zero-size buffers and still count) and releases every temporary (including
/// an immutable input's copy); the witness measures net live delta, so a
/// refusal that allocates transient output/GESVD buffers and drops them also
/// reads `0`. A NaN `rcond` is the only refusal rejected before any allocation.
/// The first default-mode linalg call on a stream also creates the stream's
/// persistent poison slot, so a warm-up call precedes the measurements.
#[cfg(feature = "alloc_trace")]
#[test]
fn lstsq_allocation_witness() {
    require_device!();
    let (m, n, k) = (8usize, 4usize, 2usize);
    for order in [RowMajor, ColMajor] {
        let dev = default_dev(order);
        let a_data = matrix_f32(m, n, 1);
        let b_data = matrix_f32(m, k, 2);
        let b = upload2_f32(&b_data, m, k, order, &dev);
        // warm-up: the first default-mode call creates the stream's poison slot
        let mut ap_w = make_padded_f32(&a_data, m, n, order, m + 4, &dev);
        drop(rt::linalg::lstsq_f((ap_w.view_mut(), b.view())).unwrap());

        let a = upload2_f32(&a_data, m, n, order, &dev);
        witness!(4, "tall immutable a: x, s, rank, residuals", rt::linalg::lstsq_f((a.view(), b.view())).unwrap());

        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        let mut ap = make_padded_f32(&a_data, m, n, order, ld, &dev);
        let raw_before = raw_host(&ap);
        witness!(
            4,
            "tall mutable padded a: four result buffers, scratch released",
            rt::linalg::lstsq_f((ap.view_mut(), b.view())).unwrap()
        );
        assert_ne!(raw_host(&ap), raw_before, "mutable tall a destroyed in place");

        let aw = upload2_f32(&matrix_f32(4, 8, 3), 4, 8, order, &dev);
        let bw = upload2_f32(&matrix_f32(4, 2, 4), 4, 2, order, &dev);
        witness!(
            4,
            "wide: four result buffers (empty residual buffer included)",
            rt::linalg::lstsq_f((aw.view(), bw.view())).unwrap()
        );

        let bv = rt::asarray((matrix_f32(m, 1, 5), [m].c(), &dev)).into_dim::<Ix1>();
        witness!(4, "vector rhs: four result buffers", rt::linalg::lstsq_f((a.view(), bv.view())).unwrap());

        let az: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([0usize, 4], &dev)).unwrap().into_dim::<Ix2>();
        let bz: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([0usize, 2], &dev)).unwrap().into_dim::<Ix2>();
        witness!(
            4,
            "zero-size slice: four (empty) result buffers, no GESVD scratch",
            rt::linalg::lstsq_f((az.view(), bz.view())).unwrap()
        );

        let a_k0 = upload2_f32(&matrix_f32(4, 4, 6), 4, 4, order, &dev);
        let b_k0: Tensor<f32, DeviceCuda, Ix2> = zeros_f(([4usize, 0], &dev)).unwrap().into_dim::<Ix2>();
        witness!(4, "k=0: four result buffers", rt::linalg::lstsq_f((a_k0.view(), b_k0.view())).unwrap());

        // NaN rcond is refused before any buffer is requested (pre-allocation)
        witness!(
            0,
            "NaN rcond pre-allocation refusal: net live delta 0",
            rt::linalg::lstsq_f((ap.view_mut(), b.view(), f32::NAN)).err().unwrap()
        );
    }
}
