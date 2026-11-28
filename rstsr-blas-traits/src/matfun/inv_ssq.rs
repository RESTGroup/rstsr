//! The inverse scaling and squaring helper, and the Briggs difference form.

use crate::prelude::*;
use num::{Complex, Float, FromPrimitive, One, Zero};
use rstsr_core::prelude_dev::*;

use super::fracpow::fractional_power_superdiag_entry;
use super::sqrtm::{sqrtm_recursion, sqrtm_recursion_complex};
use super::{at, at_mut, matmul_tight, ScalarOfComplex};

/// `r = a^(1 / 2^k) - 1` in Al-Mohy's Briggs form (algorithm (2) of his
/// 2012 paper), avoiding subtractive cancellation. `k >= 0`.
pub fn briggs_helper<F>(a: Complex<F>, k: i32) -> Complex<F>
where
    F: Float + num::FromPrimitive,
{
    let one = F::one();
    if k == 0 {
        return a - Complex::new(one, F::zero());
    } else if k == 1 {
        return a.sqrt() - Complex::new(one, F::zero());
    }
    let mut k_hat = k;
    let mut a = a;
    // arg(a) >= pi / 2: one extra root first
    let half_pi = F::from_f64(std::f64::consts::FRAC_PI_2).unwrap();
    if a.arg() >= half_pi {
        a = a.sqrt();
        k_hat -= 1;
    }
    let z0 = a - Complex::new(one, F::zero());
    a = a.sqrt();
    let mut r = a + Complex::new(one, F::zero());
    for _ in 1..k_hat {
        a = a.sqrt();
        r = r * (a + Complex::new(one, F::zero()));
    }
    z0 / r
}

/// The inverse scaling and squaring helper (SciPy `_inverse_squaring_helper`):
/// `s0` diagonal-halving roots, then the degree selection loop on the 1-norms
/// of the powers of `T - I` — the **exact** norms formed by `GEMM` on the
/// buffer (SciPy's `_onenormest` block estimator is a speed device for its
/// scalar loops; D14) — then the Briggs diagonal and the fractional-power
/// superdiagonal replacement of `R = T^(1/2^s) - I`.
///
/// `theta` is indexed `1..=7` (`theta[0]` unused). Returns `(R, s, m)`: the
/// tight column-major `R`, the root count and the Padé degree. An error
/// means a zero diagonal (nothing to build the roots on) or a failed
/// triangular square root.
pub fn inverse_squaring_helper<T, B>(
    t0: &[T],
    ld: usize,
    n: usize,
    theta: &[T::Real],
    device: &B,
    fractional_power_replacement: bool,
) -> Result<(Vec<T>, usize, usize)>
where
    T: BlasFloat + ScalarOfComplex,
    T::Real: Float + FromPrimitive,
    B: LapackDriverAPI<T> + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    // s0: the smallest s with max |lambda^(1/2^s) - 1| <= theta[7], where the
    // per-position eigenvalue estimate is the 1x1 diagonal or, under a 2x2
    // block, the pair modulus sqrt(|det|) (a zero diagonal of a quasi block
    // is not singular). A truly singular form errors (D10).
    let mut s0 = 0usize;
    let mut tmp_diag: Vec<Complex<T::Real>> = Vec::with_capacity(n);
    {
        let mut j = 0;
        while j < n {
            let a = Complex::new(at(t0, ld, j, j).re(), at(t0, ld, j, j).im());
            let sub = if j + 1 < n {
                let v = at(t0, ld, j + 1, j);
                Complex::new(v.re(), v.im())
            } else {
                Complex::zero()
            };
            if j + 1 < n && sub != Complex::zero() {
                let d = Complex::new(at(t0, ld, j + 1, j + 1).re(), at(t0, ld, j + 1, j + 1).im());
                let b = Complex::new(at(t0, ld, j, j + 1).re(), at(t0, ld, j, j + 1).im());
                let det = a * d - b * sub;
                if det == Complex::zero() {
                    return rstsr_invalid!("inverse squaring: a 2x2 block of T is singular");
                }
                // the block eigenvalues: a +- i sqrt(-b c) for the
                // standardized complex pair (b c < 0), otherwise the real
                // pair a +- sqrt(b c)
                let bc = b * sub;
                let mu = (bc.neg()).sqrt();
                let (l1, l2) = if bc.re < T::Real::zero() {
                    // the standardized pair: a +- i mu
                    let i_mu = Complex::new(mu.im, mu.norm());
                    (a + i_mu, a - i_mu)
                } else {
                    (a + bc.sqrt(), a - bc.sqrt())
                };
                tmp_diag.push(l1);
                tmp_diag.push(l2);
                j += 2;
            } else {
                if a == Complex::zero() {
                    return rstsr_invalid!("inverse squaring: the diagonal entries of T must be nonzero");
                }
                tmp_diag.push(a);
                j += 1;
            }
        }
    }
    let seven = theta[7];
    let mut max_dev = tmp_diag.iter().map(|x| (*x - Complex::one()).norm()).fold(T::Real::zero(), T::Real::max);
    while max_dev > seven {
        for x in tmp_diag.iter_mut() {
            *x = x.sqrt();
        }
        s0 += 1;
        max_dev = tmp_diag.iter().map(|x| (*x - Complex::one()).norm()).fold(T::Real::zero(), T::Real::max);
    }

    // the s0 square roots of the whole matrix; the real recursion (the 2x2
    // closed forms) so a quasi block with a zero diagonal survives
    let real_form = core::mem::size_of::<T>() == core::mem::size_of::<T::Real>();
    let tri_sqrt = |t: &Vec<T>, device: &B| -> Result<Vec<T>> {
        if real_form {
            let mut buf = t.clone();
            sqrtm_recursion(buf.as_mut_slice(), n, n, device)?;
            Ok(buf)
        } else {
            let mut buf = t.clone();
            sqrtm_recursion_complex(buf.as_mut_slice(), n, n, device)?;
            Ok(buf)
        }
    };
    let mut t: Vec<T> = t0.to_vec();
    for _ in 0..s0 {
        t = tri_sqrt(&t, device)?;
    }

    // the degree selection on the exact 1-norms of the powers of T - I
    let one = T::one();
    let subtract_identity = |buf: &[T]| -> Vec<T> {
        let mut m_i = buf.to_vec();
        for j in 0..n {
            *at_mut(&mut m_i, n, j, j) = *at(&m_i, n, j, j) - one;
        }
        m_i
    };
    let norm_of_power = |buf: &[T], k: usize| -> Result<T::Real> {
        let mut power = buf.to_vec();
        for _ in 1..k {
            power = matmul_tight(&power, n, n, buf, n, device)?;
        }
        // the exact 1-norm: the maximum column sum of the absolute values
        let mut max_col = T::Real::zero();
        for j in 0..n {
            let col_sum: T::Real = (0..n).map(|i| power[i + j * n].abs()).fold(T::Real::zero(), T::Real::max);
            max_col = max_col.max(col_sum);
        }
        Ok(max_col)
    };
    let rt = |x: T::Real, p: f64| -> T::Real { x.powf(T::Real::from_f64(p).unwrap()) };

    let mut s = s0;
    let mut k = 0usize;
    let mut m_minus_i = subtract_identity(&t);
    let d2 = rt(norm_of_power(&m_minus_i, 2)?, 0.5);
    let mut d3 = rt(norm_of_power(&m_minus_i, 3)?, 1.0 / 3.0);
    let a2 = d2.max(d3);
    let mut m: Option<usize> = (1..=2).find(|&i| a2 <= theta[i]);
    while m.is_none() {
        if s > s0 {
            d3 = rt(norm_of_power(&m_minus_i, 3)?, 1.0 / 3.0);
        }
        let d4 = rt(norm_of_power(&m_minus_i, 4)?, 0.25);
        let a3 = d3.max(d4);
        if a3 <= theta[7] {
            match (3..=7).find(|&i| a3 <= theta[i]) {
                Some(j1) if j1 <= 6 => {
                    m = Some(j1);
                    break;
                },
                _ => {
                    if a3 / T::Real::from_f64(2.0).unwrap() <= theta[5] && k < 2 {
                        k += 1;
                        t = tri_sqrt(&t, device)?;
                        s += 1;
                        m_minus_i = subtract_identity(&t);
                        continue;
                    }
                },
            }
        }
        let d5 = rt(norm_of_power(&m_minus_i, 5)?, 0.2);
        let a4 = d4.max(d5);
        let eta = a3.min(a4);
        m = (6..=7).find(|&i| eta <= theta[i]);
        if m.is_some() {
            break;
        }
        t = tri_sqrt(&t, device)?;
        s += 1;
        m_minus_i = subtract_identity(&t);
    }
    let m = m.expect("inverse squaring: the Pade degree selection did not terminate");

    // R = T - I
    let mut r: Vec<T> = t;
    for j in 0..n {
        *at_mut(&mut r, n, j, j) = *at(&r, n, j, j) - one;
    }

    // the Briggs diagonal and the fractional-power superdiagonal replacement
    // (the fractional-matrix-power caller only; skipped when the principal
    // branch does not exist at T0: a negative diagonal entry with zero
    // imaginary part)
    let has_principal_branch = fractional_power_replacement
        && (0..n).all(|j| at(t0, ld, j, j).re() > T::Real::zero() || at(t0, ld, j, j).im() != T::Real::zero());
    if has_principal_branch {
        for j in 0..n {
            let a = at(t0, ld, j, j);
            let r_jj = briggs_helper(Complex::new(a.re(), a.im()), s as i32);
            *at_mut(&mut r, n, j, j) = T::scalar_from_complex(r_jj);
        }
        let p = T::Real::from_f64(2.0).unwrap().powi(-(s as i32));
        for j in 0..n.saturating_sub(1) {
            let l1 = at(t0, ld, j, j);
            let l2 = at(t0, ld, j + 1, j + 1);
            let t12 = at(t0, ld, j, j + 1);
            let f12 = fractional_power_superdiag_entry(
                Complex::new(l1.re(), l1.im()),
                Complex::new(l2.re(), l2.im()),
                Complex::new(t12.re(), t12.im()),
                p,
            );
            *at_mut(&mut r, n, j, j + 1) = T::scalar_from_complex(f12);
        }
    }
    Ok((r, s, m))
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_briggs_helper() {
        // the plan's table: briggs(2 + 0.5i, s = 1) and (s = 3)
        let a = Complex::new(2.0_f64, 0.5_f64);
        let r1 = briggs_helper(a, 1);
        let expected1 = Complex::new(0.425053124063947_f64, 0.17543205637629383_f64);
        assert!((r1 - expected1).norm() < 1e-15, "{r1:?}");
        let r3 = briggs_helper(a, 3);
        let expected3 = Complex::new(0.09413434652744015_f64, 0.033515422950366164_f64);
        assert!((r3 - expected3).norm() < 1e-15, "{r3:?}");
        // k = 0 is a - 1
        let r0 = briggs_helper(a, 0);
        assert!((r0 - (a - Complex::new(1.0_f64, 0.0_f64))).norm() < 1e-15);
        // the family agrees with the plain root: a^(1/2^k) - 1
        for k in [2, 3, 4] {
            let r = briggs_helper(a, k);
            let p = 2.0f64.powi(-k);
            let plain = a.powf(p) - Complex::new(1.0_f64, 0.0_f64);
            assert!((r - plain).norm() < 1e-14, "k = {k}: {r:?} vs {plain:?}");
        }
    }
}
