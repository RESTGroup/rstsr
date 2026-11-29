//! The matrix exponential (SciPy `_matfuncs_expm.c`, the Al-Mohy & Higham
//! 2009 scaling-and-squaring Pade): the degree `m` in `{3, 5, 7, 9, 13}` from
//! the 1-norm estimates, `R = I + 2 (V - U)^-1 U`, `s` squarings. Exact
//! 1-norms of `A^8` / `A^10` for every `n` (SciPy switches to a 1-norm
//! estimator at `n >= 400`). A triangular input refreshes its diagonal and
//! first off-diagonal with the exact values after every squaring.

use num::complex::ComplexFloat;
use num::{Complex, Float, One, Zero};

use super::{into_scalar_keep_real, is_complex_dtype, matmul_tight};
use crate::blas_scalar::BlasFloat;
use crate::lapack_solve::GESV;
use crate::trait_def::LapackDriverAPI;
use rstsr_core::prelude::*;
use rstsr_core::prelude_dev::*;

/* #region small helpers */

/// The exact `!= 0` bandwidth scan (SciPy `bandwidth_d`) of a tight col-major
/// buffer.
pub(crate) fn bandwidth_scan<T>(a: &[T], n: usize) -> (usize, usize)
where
    T: ComplexFloat,
{
    let mut lb = 0;
    let mut r = n - 1;
    while r > 0 {
        let limit = r.saturating_sub(lb).min(n);
        for c in 0..limit {
            if a[r + c * n] != T::zero() {
                lb = r - c;
                break;
            }
        }
        if r <= lb {
            break;
        }
        r -= 1;
    }
    let mut ub = 0;
    for r in 0..n.saturating_sub(1) {
        let mut c = n - 1;
        while c > r + ub {
            if a[r + c * n] != T::zero() {
                ub = c - r;
                break;
            }
            c -= 1;
        }
        if r + ub + 1 > n {
            break;
        }
    }
    (lb, ub)
}

/// The 1-norm of a col-major buffer (largest absolute column sum).
pub(crate) fn norm1<T>(a: &[T], n: usize) -> T::Real
where
    T: ComplexFloat,
    T::Real: Float,
{
    let mut best = T::Real::zero();
    for j in 0..n {
        let s = (0..n).fold(T::Real::zero(), |acc, i| acc + a[i + j * n].abs());
        if s > best {
            best = s;
        }
    }
    best
}

/// `out = |A| x` for a col-major `A` and real vectors (the estimator spins).
fn abs_matvec<R>(abs_a: &[R], x: &[R], out: &mut [R], n: usize)
where
    R: num::Float,
{
    for i in 0..n {
        out[i] = (0..n).fold(R::zero(), |acc, j| acc + abs_a[i + j * n] * x[j]);
    }
}

/// `2k` more multiplications of the running vector by `|A|` (SciPy's loop
/// of `k` iterations, two matvecs each).
fn spin_chain<R>(abs_a: &[R], w: &mut [R], tmp: &mut [R], k: usize, n: usize)
where
    R: num::Float,
{
    for _ in 0..2 * k {
        abs_matvec(abs_a, w, tmp, n);
        w.swap_with_slice(tmp);
    }
}

/// The largest entry of the spin vector.
fn spin_max<R>(w: &[R]) -> R
where
    R: num::Float,
{
    w.iter().fold(R::zero(), |m, &v| m.max(v))
}

/// `ceil(log2(x) / div)` clamped to `[0, cap]`: the estimator's `lm`, where the
/// over- and underflow infinities mean "no extra scaling" (zero).
fn usize_ceil_log2<R>(x: R, div: usize, cap: usize) -> usize
where
    R: num::Float,
{
    let c = (x.log2() / R::from(div).unwrap()).ceil();
    if !c.is_finite() || c <= R::zero() {
        0
    } else {
        c.min(R::from(cap).unwrap()).to_usize().unwrap_or(0)
    }
}

/// `2^-s` by exact halvings.
fn pow2_neg<R>(s: usize) -> R
where
    R: num::Float,
{
    let two = R::one() + R::one();
    let mut p = R::one();
    for _ in 0..s {
        p = p / two;
    }
    p
}

/// `num / den` for the divided difference of the triangular refresh: Smith's
/// algorithm (the naive complex division squares `|den|`, which overflows or
/// underflows for a tiny diagonal difference).
fn sinch_div<T>(num: T, den: T) -> T
where
    T: BlasFloat,
{
    if !is_complex_dtype::<T>() {
        return num / den;
    }
    let (n_re, n_im) = (<T as ComplexFloat>::re(num), <T as ComplexFloat>::im(num));
    let (d_re, d_im) = (<T as ComplexFloat>::re(den), <T as ComplexFloat>::im(den));
    let (re, im) = if <T::Real as Float>::abs(d_re) >= <T::Real as Float>::abs(d_im) {
        let r = d_im / d_re;
        let d = d_re + r * d_im;
        ((n_re + r * n_im) / d, (n_im - r * n_re) / d)
    } else {
        let r = d_re / d_im;
        let d = d_re * r + d_im;
        ((n_re * r + n_im) / d, (n_im * r - n_re) / d)
    };
    into_scalar_keep_real(Complex::new(re, im))
}

/* #endregion */

/* #region degree selection */

/// The Padé degree `m`, the scaling `s` and the (scaled) powers of one slice.
pub struct ExpmPrep<T> {
    pub m: usize,
    pub s: usize,
    pub a: Vec<T>,
    pub a2: Vec<T>,
    pub a4: Vec<T>,
    pub a6: Vec<T>,
    /// `A^8`; filled whenever the `m = 9` arm can still be taken.
    pub a8: Vec<T>,
}

/// SciPy's `pick_pade_structure` with the exact `A^8` / `A^10` norms.
pub fn pick_pade_structure<T, B>(a: &[T], n: usize, device: &B) -> Result<ExpmPrep<T>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>
        + DeviceAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceRawAPI<MaybeUninit<T>, Raw = Vec<MaybeUninit<T>>>
        + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    let c = |v: f64| -> T::Real { <T::Real as num::NumCast>::from(v).unwrap() };
    let theta = [
        c(1.495585217958292e-002),
        c(2.53939833006323e-1),
        c(9.504178996162932e-001),
        c(2.097847961257068e+000),
        c(4.25),
    ];
    // SciPy's single-precision paths carry their own `coeff` table
    let coeff = if core::mem::size_of::<T::Real>() == 4 {
        [
            c(6.008148193359375e-3),
            c(5.995651245117188e2),
            c(2.67501968e8),
            c(3.52524808749056e14),
            c(6.750272251550805e27),
        ]
    } else {
        [
            c(1.1191048088221578e-11),
            c(1.1167770708198077e-06),
            c(4.982612431049347e-1),
            c(6.56628625e5),
            c(1.2573361865339437e+19),
        ]
    };

    let mut abs_a: Vec<T::Real> = a.iter().map(|&v| v.abs()).collect();
    let mut w = vec![T::Real::one(); n];
    let mut tmp = vec![T::Real::zero(); n];
    abs_matvec(&abs_a, &w, &mut tmp, n);
    core::mem::swap(&mut w, &mut tmp);
    let mut norm_a = spin_max(&w);

    let a2 = matmul_tight(a, n, n, a, n, device)?;
    let a4 = matmul_tight(&a2, n, n, &a2, n, device)?;
    let a6 = matmul_tight(&a4, n, n, &a2, n, device)?;
    let d4 = <T::Real as Float>::powf(norm1(&a4, n), c(0.25));
    let d6 = <T::Real as Float>::powf(norm1(&a6, n), c(1.0 / 6.0));
    let eta0 = d4.max(d6);
    let eta1 = eta0;

    // m = 3: the 1-norm estimate of |A|^7 (6 spins after the first)
    spin_chain(&abs_a, &mut w, &mut tmp, 3, n);
    let lm = usize_ceil_log2(spin_max(&w) / norm_a / coeff[0], 6, 1024);
    if eta0 < theta[0] && lm == 0 {
        return Ok(ExpmPrep { m: 3, s: 0, a: a.to_vec(), a2, a4, a6, a8: Vec::new() });
    }

    // m = 5: the 1-norm estimate of |A|^11
    spin_chain(&abs_a, &mut w, &mut tmp, 2, n);
    let lm = usize_ceil_log2(spin_max(&w) / norm_a / coeff[1], 10, 1024);
    if eta1 < theta[1] && lm == 0 {
        return Ok(ExpmPrep { m: 5, s: 0, a: a.to_vec(), a2, a4, a6, a8: Vec::new() });
    }

    // m = 7: eta2 with the exact 1-norm of A^8
    let a8 = matmul_tight(&a4, n, n, &a4, n, device)?;
    let d8 = <T::Real as Float>::powf(norm1(&a8, n), c(0.125));
    let eta2 = d6.max(d8);
    spin_chain(&abs_a, &mut w, &mut tmp, 2, n);
    let lm = usize_ceil_log2(spin_max(&w) / norm_a / coeff[2], 14, 1024);
    if eta2 < theta[2] && lm == 0 {
        return Ok(ExpmPrep { m: 7, s: 0, a: a.to_vec(), a2, a4, a6, a8 });
    }

    // m = 9
    spin_chain(&abs_a, &mut w, &mut tmp, 2, n);
    let lm = usize_ceil_log2(spin_max(&w) / norm_a / coeff[3], 18, 1024);
    if eta2 < theta[3] && lm == 0 {
        return Ok(ExpmPrep { m: 9, s: 0, a: a.to_vec(), a2, a4, a6, a8 });
    }

    // m = 13: scale-square by eta4, then the |A|^27 chain adds to `s`
    let a10 = matmul_tight(&a6, n, n, &a4, n, device)?;
    let d10 = <T::Real as Float>::powf(norm1(&a10, n), c(0.1));
    let eta3 = d8.max(d10);
    let eta4 = eta2.min(eta3);
    let mut s = usize_ceil_log2(eta4 / theta[4], 1, 1024);
    if s != 0 {
        // the spin vector holds |A|^19 x 1 after 19 matvecs; the abs matrix
        // and the norm are rescaled to `A / 2^s`
        let p = pow2_neg::<T::Real>(s);
        for v in abs_a.iter_mut() {
            *v = *v * p;
        }
        let w19 = pow2_neg::<T::Real>(19 * s);
        for v in w.iter_mut() {
            *v = *v * w19;
        }
        norm_a = norm_a * p;
    }
    spin_chain(&abs_a, &mut w, &mut tmp, 4, n);
    let lm = usize_ceil_log2(spin_max(&w) / norm_a / coeff[4], 26, 1024);
    s += lm;

    let prep = if s != 0 {
        let (p0, p1, p2, p3) = (
            pow2_neg::<T::Real>(s),
            pow2_neg::<T::Real>(2 * s),
            pow2_neg::<T::Real>(4 * s),
            pow2_neg::<T::Real>(6 * s),
        );
        let scale = |mut v: Vec<T>, f: T::Real| -> Vec<T> {
            for e in v.iter_mut() {
                *e = *e * f;
            }
            v
        };
        ExpmPrep { m: 13, s, a: scale(a.to_vec(), p0), a2: scale(a2, p1), a4: scale(a4, p2), a6: scale(a6, p3), a8 }
    } else {
        ExpmPrep { m: 13, s: 0, a: a.to_vec(), a2, a4, a6, a8 }
    };
    Ok(prep)
}

/* #endregion */

/* #region the Pade rational form */

/// `sum(parts)` entry-wise, left to right.
fn lin_comb<T>(parts: &[(&[T], T)], n2: usize) -> Vec<T>
where
    T: BlasFloat,
{
    let mut out = vec![T::zero(); n2];
    for (buf, f) in parts {
        for (o, &v) in out.iter_mut().zip(buf.iter()) {
            *o = *o + v * *f;
        }
    }
    out
}

/// `sum(parts) + diag * I` entry-wise.
fn lin_comb_diag<T>(parts: &[(&[T], T)], diag: T, n: usize) -> Vec<T>
where
    T: BlasFloat,
{
    let mut out = lin_comb(parts, n * n);
    for i in 0..n {
        out[i + i * n] = out[i + i * n] + diag;
    }
    out
}

/// The `U` (odd) and `V` (even) parts of the Padé approximant of degree `m`
/// for the scaled `A`; the coefficient tables are SciPy's.
pub(crate) fn pade_uv<T, B>(prep: &ExpmPrep<T>, n: usize, device: &B) -> Result<(Vec<T>, Vec<T>)>
where
    T: BlasFloat + num::FromPrimitive,
    B: LapackDriverAPI<T>
        + DeviceAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceRawAPI<MaybeUninit<T>, Raw = Vec<MaybeUninit<T>>>
        + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    let c = |v: f64| -> T { <T as num::FromPrimitive>::from_f64(v).unwrap() };
    let n2 = n * n;
    let a = &prep.a;
    let a2 = &prep.a2;
    let a4 = &prep.a4;
    let a6 = &prep.a6;
    let one = c(1.0);
    let (u, v) = match prep.m {
        3 => {
            let b = [c(120.0), c(60.0), c(12.0)];
            let u = matmul_tight(a2, n, n, a, n, device)?;
            let u = lin_comb(&[(&u, one), (a, b[1])], n2);
            let v = lin_comb_diag(&[(a2, b[2])], b[0], n);
            (u, v)
        },
        5 => {
            let b = [c(30240.0), c(15120.0), c(3360.0), c(420.0), c(30.0)];
            let inner = lin_comb_diag(&[(a4, one), (a2, b[3])], b[1], n);
            let u = matmul_tight(&inner, n, n, a, n, device)?;
            let v = lin_comb_diag(&[(a4, b[4]), (a2, b[2])], b[0], n);
            (u, v)
        },
        7 => {
            let b = [c(17297280.0), c(8648640.0), c(1995840.0), c(277200.0), c(25200.0), c(1512.0), c(56.0)];
            let inner = lin_comb_diag(&[(a6, one), (a4, b[5]), (a2, b[3])], b[1], n);
            let u = matmul_tight(&inner, n, n, a, n, device)?;
            let v = lin_comb_diag(&[(a6, b[6]), (a4, b[4]), (a2, b[2])], b[0], n);
            (u, v)
        },
        9 => {
            let b = [
                c(17643225600.0),
                c(8821612800.0),
                c(2075673600.0),
                c(302702400.0),
                c(30270240.0),
                c(2162160.0),
                c(110880.0),
                c(3960.0),
                c(90.0),
            ];
            let a8 = &prep.a8;
            let inner = lin_comb_diag(&[(a8, one), (a6, b[7]), (a4, b[5]), (a2, b[3])], b[1], n);
            let u = matmul_tight(&inner, n, n, a, n, device)?;
            let v = lin_comb_diag(&[(a8, b[8]), (a6, b[6]), (a4, b[4]), (a2, b[2])], b[0], n);
            (u, v)
        },
        _ => {
            let b = [
                c(64764752532480000.0),
                c(32382376266240000.0),
                c(7771770303897600.0),
                c(1187353796428800.0),
                c(129060195264000.0),
                c(10559470521600.0),
                c(670442572800.0),
                c(33522128640.0),
                c(1323241920.0),
                c(40840800.0),
                c(960960.0),
                c(16380.0),
                c(182.0),
            ];
            let t1 = lin_comb(&[(a6, one), (a4, b[11]), (a2, b[9])], n2);
            let inner = matmul_tight(a6, n, n, &t1, n, device)?;
            let u_mid = lin_comb_diag(&[(&inner, one), (a6, b[7]), (a4, b[5]), (a2, b[3])], b[1], n);
            let u = matmul_tight(&u_mid, n, n, a, n, device)?;
            let t2 = lin_comb(&[(a6, b[12]), (a4, b[10]), (a2, b[8])], n2);
            let tv = matmul_tight(a6, n, n, &t2, n, device)?;
            let v = lin_comb_diag(&[(&tv, one), (a6, b[6]), (a4, b[4]), (a2, b[2])], b[0], n);
            (u, v)
        },
    };
    Ok((u, v))
}

/// `R = I + 2 (V - U)^-1 U` through `?GESV`.
fn solve_uv<T, B>(u: &[T], v: &[T], n: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let d: Vec<T> = v.iter().zip(u.iter()).map(|(&x, &y)| x - y).collect();
    let b: Vec<T> = u.iter().map(|&x| x + x).collect();
    let d_t = asarray_f((d, [n, n].f(), device))?.into_dim::<Ix2>();
    let mut b_t = asarray_f((b, [n, n].f(), device))?.into_dim::<Ix2>();
    let (_lu, _piv, x) = GESV::default().a(d_t.view()).b(b_t.view_mut()).build()?.run()?;
    let mut r = x.into_owned().raw().clone();
    let one = T::one();
    for i in 0..n {
        r[i + i * n] = r[i + i * n] + one;
    }
    Ok(r)
}

/* #endregion */

/* #region the triangular refresh */

/// Fragment 2.1 of Al-Mohy & Higham (2009): after the k-th squaring the
/// matrix approximates `exp(A 2^-(s-k))`, whose diagonal and first
/// off-diagonal have the closed forms (the input values are unscaled).
fn apply_refresh<T>(r: &mut [T], diag: &[T], off: &[T], lower: bool, scale: T::Real, n: usize)
where
    T: BlasFloat,
{
    let d: Vec<T> = diag.iter().map(|&v| v * scale).collect();
    let e: Vec<T> = d.iter().map(|&v| v.exp()).collect();
    for i in 0..n {
        r[i + i * n] = e[i];
    }
    for i in 0..n - 1 {
        let diff = d[i + 1] - d[i];
        let sinch = if diff == T::zero() { e[i] } else { sinch_div(e[i + 1] - e[i], diff) };
        let entry = sinch * off[i] * scale;
        if lower {
            r[(i + 1) + i * n] = entry;
        } else {
            r[i + (i + 1) * n] = entry;
        }
    }
}

/* #endregion */

/// The matrix exponential of one tight col-major `n x n` slice.
pub fn expm_kernel<T, B>(a: &[T], n: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>
        + DeviceAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceRawAPI<MaybeUninit<T>, Raw = Vec<MaybeUninit<T>>>
        + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![a[0].exp()]);
    }
    let (lb, ub) = bandwidth_scan(a, n);
    if lb == 0 && ub == 0 {
        let mut r = vec![T::zero(); n * n];
        for i in 0..n {
            r[i + i * n] = a[i + i * n].exp();
        }
        return Ok(r);
    }
    let refresh = (lb == 0 || ub == 0).then(|| {
        let lower = ub == 0;
        let diag: Vec<T> = (0..n).map(|i| a[i + i * n]).collect();
        let off: Vec<T> = if lower {
            (0..n - 1).map(|i| a[(i + 1) + i * n]).collect()
        } else {
            (0..n - 1).map(|i| a[i + (i + 1) * n]).collect()
        };
        (diag, off, lower)
    });
    let prep = pick_pade_structure(a, n, device)?;
    let (u, v) = pade_uv(&prep, n, device)?;
    let mut r = solve_uv(&u, &v, n, device)?;
    for k in 1..=prep.s {
        r = matmul_tight(&r, n, n, &r, n, device)?;
        if let Some((diag, off, lower)) = &refresh {
            apply_refresh(&mut r, diag, off, *lower, pow2_neg(prep.s - k), n);
        }
    }
    Ok(r)
}

/* #region unit tests (device-free) */

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_bandwidth_scan() {
        // col-major [[1, 2, 0], [0, 3, 4], [0, 0, 5]]: upper triangular
        let t = vec![1.0_f64, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0];
        assert_eq!(bandwidth_scan(&t, 3), (0, 1));
        // col-major [[1, 0, 0], [2, 3, 0], [0, 4, 5]]: lower triangular
        let l = vec![1.0_f64, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0];
        assert_eq!(bandwidth_scan(&l, 3), (1, 0));
        // diagonal
        let d = vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0];
        assert_eq!(bandwidth_scan(&d, 3), (0, 0));
        // lower bandwidth 1, upper bandwidth 2
        let f = vec![1.0_f64, 2.0, 0.0, 3.0, 4.0, 5.0, 7.0, 8.0, 6.0];
        assert_eq!(bandwidth_scan(&f, 3), (1, 2));
    }

    #[test]
    fn test_norm1() {
        // col-major [[1, -2], [3, 4]]: column sums 4 and 6
        let a = vec![1.0_f64, 3.0, -2.0, 4.0];
        assert!((norm1(&a, 2) - 6.0).abs() < 1e-15);
        // complex entries carry their magnitudes (column 0 = [1+i, 3])
        let c = vec![Complex::new(1.0_f64, 1.0), Complex::new(3.0, 0.0), Complex::zero(), Complex::zero()];
        assert!((norm1(&c, 2) - Complex::new(1.0_f64, 1.0).abs() - 3.0).abs() < 1e-15);
    }

    #[test]
    fn test_usize_ceil_log2() {
        assert_eq!(usize_ceil_log2(4.0_f64, 1, 1024), 2);
        assert_eq!(usize_ceil_log2(4.1_f64, 1, 1024), 3);
        assert_eq!(usize_ceil_log2(1.0_f64, 1, 1024), 0);
        assert_eq!(usize_ceil_log2(0.5_f64, 1, 1024), 0);
        assert_eq!(usize_ceil_log2(0.0_f64, 1, 1024), 0);
        // the estimator's divisor: 2^27 through / 26 is two extra scalings
        assert_eq!(usize_ceil_log2(2.0_f64.powi(27), 26, 1024), 2);
        assert_eq!(usize_ceil_log2(2.0_f64.powi(26), 26, 1024), 1);
        assert_eq!(usize_ceil_log2(f64::INFINITY, 26, 1024), 0);
        assert_eq!(usize_ceil_log2(f64::NAN, 26, 1024), 0);
    }

    #[test]
    fn test_pow2_neg() {
        assert!(pow2_neg::<f64>(0) == 1.0);
        assert_eq!(pow2_neg::<f64>(3), 0.125);
        assert_eq!(pow2_neg::<f64>(18), 2.0_f64.powi(-18));
    }

    #[test]
    fn test_sinch_div() {
        // the real branch is the plain division
        assert!((sinch_div(6.0_f64, 3.0) - 2.0).abs() < 1e-15);
        // the complex branch matches the naive quotient for a benign `den`
        let n = Complex::new(3.0_f64, 1.0);
        let d = Complex::new(1.0_f64, -0.5);
        let got = sinch_div(n, d);
        let want = n / d;
        assert!((got - want).norm() < 1e-15);
        // a tiny `den` does not overflow: |den|^2 would underflow to zero
        let tiny = Complex::new(1e-200_f64, 0.0);
        let got_tiny = sinch_div(Complex::new(1.0_f64, 2.0), tiny);
        assert!((got_tiny.re - 1e200).abs() / 1e200 < 1e-8 && (got_tiny.im - 2e200).abs() / 2e200 < 1e-8);
    }

    #[test]
    fn test_apply_refresh() {
        // [[0, 1], [0, 0]] at scale 1: exp = [[1, 1], [0, 1]]; a repeated
        // diagonal takes the limit branch (the superdiagonal is r[2])
        let mut r = vec![0.7_f64, 0.0, 0.9, 0.7];
        apply_refresh(&mut r, &[0.0_f64, 0.0], &[1.0_f64], false, 1.0, 2);
        assert!(
            (r[0] - 1.0).abs() < 1e-14
                && r[1].abs() < 1e-14
                && (r[2] - 1.0).abs() < 1e-14
                && (r[3] - 1.0).abs() < 1e-14
        );
        // distinct diagonals: the divided difference
        let mut r = vec![0.0_f64; 4];
        apply_refresh(&mut r, &[0.3_f64, 1.7], &[2.0_f64], false, 1.0, 2);
        let want = 2.0 * (1.7_f64.exp() - 0.3_f64.exp()) / (1.7 - 0.3);
        assert!((r[2] - want).abs() < 1e-14);
        // the lower branch writes the subdiagonal (r[1])
        let mut r = vec![0.0_f64; 4];
        apply_refresh(&mut r, &[0.3_f64, 1.7], &[2.0_f64], true, 1.0, 2);
        assert!((r[1] - want).abs() < 1e-14 && r[2] == 0.0);
    }
}

/* #endregion */
