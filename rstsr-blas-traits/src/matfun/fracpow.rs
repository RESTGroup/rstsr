//! The fractional matrix power of a triangular buffer: the continued-fraction
//! Padé and the Schur-Padé remainder algorithm.

use crate::prelude::*;
use num::{Complex, Float, FromPrimitive, Zero};
use rstsr_core::prelude_dev::*;

use super::inv_ssq::inverse_squaring_helper;
use super::logm::unwindk;
use super::{at, at_mut, matmul_tight, ScalarOfComplex};

/// The superdiagonal entry of a fractional matrix power (Eq. (5.6) of Higham
/// & Lin 2011).
pub fn fractional_power_superdiag_entry<F>(l1: Complex<F>, l2: Complex<F>, t12: Complex<F>, p: F) -> Complex<F>
where
    F: Float + num::FromPrimitive,
{
    let two = F::from_f64(2.0).unwrap();
    if l1 == l2 {
        t12 * p * l1.powf(p - F::one())
    } else if (l2 - l1).norm() > (l1 + l2).norm() / two {
        t12 * (l2.powf(p) - l1.powf(p)) / (l2 - l1)
    } else {
        // Eq. (5.5) of Higham & Lin 2011
        let z = (l2 - l1) / (l2 + l1);
        let log_l1 = l1.ln();
        let log_l2 = l2.ln();
        let arctanh_z = z.atanh();
        let tmp_a = t12 * (Complex::new(p / two, F::zero()) * (log_l2 + log_l1)).exp();
        let tmp_u = unwindk(log_l2 - log_l1);
        let tmp_b = if tmp_u != 0 {
            Complex::new(p, F::zero())
                * (arctanh_z
                    + Complex::new(F::zero(), F::from_f64(std::f64::consts::PI).unwrap())
                        * F::from_f64(tmp_u as f64).unwrap())
        } else {
            Complex::new(p, F::zero()) * arctanh_z
        };
        let tmp_c = (Complex::new(two, F::zero()) * tmp_b.sinh()) / (l2 - l1);
        tmp_a * tmp_c
    }
}

/// The constant of the continued fraction (SciPy
/// `_fractional_power_pade_constant`); `i >= 1`, `-1 < t < 1`.
pub fn fractional_power_pade_constant<F>(i: usize, t: F) -> F
where
    F: Float + num::FromPrimitive,
{
    let two = F::from_f64(2.0).unwrap();
    if i == 1 {
        -t
    } else if i % 2 == 0 {
        let j = (i / 2) as f64;
        (F::from_f64(-j).unwrap() + t) / (two * F::from_f64(2.0 * j - 1.0).unwrap())
    } else {
        let j = ((i - 1) / 2) as f64;
        (F::from_f64(-j).unwrap() - t) / (two * F::from_f64(2.0 * j + 1.0).unwrap())
    }
}

/// The degree-`m` Padé approximation of the fractional power `t` of the
/// upper-triangular `R` (`-1 < t < 1`), by the continued fraction of
/// algorithm (4.1) of Higham & Lin 2011, bottom-up: `2m` triangular solves
/// through the `?TRSM` builder (`(I + Y) x = R c(j, t)`, upper triangular,
/// non-unit diagonal).
pub fn fractional_power_pade<T, B>(r: &[T], n: usize, t: T::Real, m: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat + ScalarOfComplex,
    T::Real: Float + FromPrimitive,
    B: LapackDriverAPI<T>,
{
    let scale_by = |buf: &[T], c: T::Real| -> Vec<T> {
        let c_t = T::scalar_from_complex(Complex::new(c, T::Real::zero()));
        buf.iter().map(|&v| v * c_t).collect()
    };
    let mut y: Vec<T> = scale_by(r, fractional_power_pade_constant(2 * m, t));
    for j in (1..(2 * m)).rev() {
        let rhs = scale_by(r, fractional_power_pade_constant(j, t));
        // the matrix I + Y (upper triangular)
        let mut i_plus_y: Vec<T> = y.clone();
        for d in 0..n {
            *at_mut(&mut i_plus_y, n, d, d) = *at(&i_plus_y, n, d, d) + T::one();
        }
        // solve (I + Y) x = rhs in place of rhs
        let a_t = asarray_f((i_plus_y, [n, n].f(), device))?.into_dim::<Ix2>();
        let mut b_t = asarray_f((rhs, [n, n].f(), device))?.into_dim::<Ix2>();
        TRSM::default()
            .a(a_t.view())
            .b(b_t.view_mut())
            .uplo(FlagUpLo::U)
            .side(FlagSide::L)
            .transa(FlagTrans::N)
            .diag(FlagDiag::N)
            .alpha(T::one())
            .build()?
            .run()?;
        y = b_t.into_owned().raw().clone();
    }
    // U = I + Y (the diagonal only)
    for d in 0..n {
        *at_mut(&mut y, n, d, d) = *at(&y, n, d, d) + T::one();
    }
    Ok(y)
}

/// The fractional power of an upper-triangular matrix for `-1 < t < 1`
/// (SciPy `_remainder_matrix_power_triu`, algorithm (3.1) of Higham & Lin
/// 2013): the diagonal shortcut, the fractional `theta` table, the inverse
/// squaring helper and the Padé evaluation, then the diagonal and
/// superdiagonal replacement with `t * 2^(-i)` before squaring back up.
pub fn remainder_matrix_power_triu<T, B>(t: &[T], ld: usize, n: usize, p: T::Real, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat + ScalarOfComplex,
    T::Real: Float + FromPrimitive,
    B: LapackDriverAPI<T> + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    // the fractional theta table of `_remainder_matrix_power_triu`
    let m_to_theta: [T::Real; 8] = [
        T::Real::zero(),
        T::Real::from_f64(1.51e-5).unwrap(),
        T::Real::from_f64(2.24e-3).unwrap(),
        T::Real::from_f64(1.88e-2).unwrap(),
        T::Real::from_f64(6.04e-2).unwrap(),
        T::Real::from_f64(1.24e-1).unwrap(),
        T::Real::from_f64(2.00e-1).unwrap(),
        T::Real::from_f64(2.79e-1).unwrap(),
    ];

    // the diagonal shortcut
    let is_diagonal = (0..n).all(|j| (0..n).all(|i| i == j || *at(t, ld, i, j) == T::zero()));
    if is_diagonal {
        let mut u: Vec<T> = vec![T::zero(); n * n];
        for j in 0..n {
            let d = at(t, ld, j, j);
            let dp = Complex::new(d.re(), d.im()).powf(p);
            *at_mut(&mut u, n, j, j) = T::scalar_from_complex(dp);
        }
        return Ok(u);
    }

    let (r, s, m) = inverse_squaring_helper(t, ld, n, &m_to_theta, device, true)?;

    // the Padé approximation expects the *negative* of R
    let mut neg_r = r.clone();
    for v in neg_r.iter_mut() {
        *v = -(*v);
    }
    let mut u = fractional_power_pade(&neg_r, n, p, m, device)?;

    // undo the inverse scaling and squaring: the diagonal and superdiagonal
    // replacement with `t * 2^(-s)` (only when the principal branch exists
    // at T0), then `s` squarings
    let has_principal_branch =
        (0..n).all(|j| at(t, ld, j, j).re() > T::Real::zero() || at(t, ld, j, j).im() != T::Real::zero());
    for i in (0..=s).rev() {
        if i < s {
            u = matmul_tight(&u, n, n, &u, n, device)?;
        } else if has_principal_branch {
            let p_i = p * T::Real::from_f64(2.0).unwrap().powi(-(i as i32));
            for j in 0..n {
                let d = at(t, ld, j, j);
                let dp = Complex::new(d.re(), d.im()).powf(p_i);
                *at_mut(&mut u, n, j, j) = T::scalar_from_complex(dp);
            }
            for j in 0..n.saturating_sub(1) {
                let l1 = at(t, ld, j, j);
                let l2 = at(t, ld, j + 1, j + 1);
                let t12 = at(t, ld, j, j + 1);
                let f12 = fractional_power_superdiag_entry(
                    Complex::new(l1.re(), l1.im()),
                    Complex::new(l2.re(), l2.im()),
                    Complex::new(t12.re(), t12.im()),
                    p_i,
                );
                *at_mut(&mut u, n, j, j + 1) = T::scalar_from_complex(f12);
            }
        }
    }
    Ok(u)
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_fractional_power_pade_constant() {
        // c(1, t) = -t; c(2, t) = (t - 1) / 2; c(3, t) = (-1 - t) / 6;
        // c(4, t) = (-2 + t) / 6
        let t = 0.25f64;
        assert!((fractional_power_pade_constant(1, t) + t).abs() < 1e-16);
        assert!((fractional_power_pade_constant(2, t) - (t - 1.0_f64) / 2.0_f64).abs() < 1e-16);
        assert!((fractional_power_pade_constant(3, t) - (-1.0_f64 - t) / 6.0_f64).abs() < 1e-16);
        assert!((fractional_power_pade_constant(4, t) - (-2.0_f64 + t) / 6.0_f64).abs() < 1e-16);
    }

    #[test]
    fn test_fractional_power_superdiag_entry() {
        // the plan's table: fp_superdiag(2 + 0.5i, 0.3_f64 - 0.2i, 0.7_f64 + 0.1i, 0.25_f64)
        let l1 = Complex::new(2.0_f64, 0.5_f64);
        let l2 = Complex::new(0.3_f64, -0.2_f64);
        let t12 = Complex::new(0.7_f64, 0.1_f64);
        let f12 = fractional_power_superdiag_entry(l1, l2, t12, 0.25_f64);
        let expected = Complex::new(0.17778698003789856_f64, 0.028991016267611473_f64);
        assert!((f12 - expected).norm() < 1e-14, "{f12:?}");
        // the equal-diagonal branch: t12 * p * l^(p - 1)
        let f12_eq = fractional_power_superdiag_entry(l1, l1, t12, 0.25_f64);
        let expected_eq = t12 * Complex::new(0.25_f64, 0.0_f64) * l1.powf(-0.75_f64);
        assert!((f12_eq - expected_eq).norm() < 1e-15);
        // the far-apart branch: t12 * (l2^p - l1^p) / (l2 - l1)
        let far1 = Complex::new(1.0_f64, 0.0_f64);
        let far2 = Complex::new(4.0_f64, 0.0_f64);
        let f12_far = fractional_power_superdiag_entry(far1, far2, t12, 0.5_f64);
        let expected_far = t12 * (far2.powf(0.5_f64) - far1.powf(0.5_f64)) / (far2 - far1);
        assert!((f12_far - expected_far).norm() < 1e-15);
    }
}
