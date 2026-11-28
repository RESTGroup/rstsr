//! The matrix logarithm of a triangular buffer: the partial-fraction Padé
//! over the Gauss-Legendre nodes, with the scalar helpers.

use crate::prelude::*;
use num::{Complex, Float, FromPrimitive, Zero};
use rstsr_core::prelude_dev::*;

use super::gauss_legendre::gauss_legendre_nodes;
use super::inv_ssq::inverse_squaring_helper;
use super::{at, at_mut, ScalarOfComplex};
use crate::lapack_solve::gesv::GESV;

/// The scalar unwinding number: `ceil((imag(z) - pi) / (2 pi))` (the sign
/// convention of Higham & Lin 2011).
pub fn unwindk<F>(z: Complex<F>) -> i32
where
    F: Float + num::FromPrimitive,
{
    let two_pi = F::from_f64(2.0 * std::f64::consts::PI).unwrap();
    let pi = F::from_f64(std::f64::consts::PI).unwrap();
    let k = ((z.im - pi) / two_pi).ceil().to_f64().unwrap();
    k as i32
}

/// The superdiagonal entry of a matrix logarithm (like Eq. (11.28) of
/// Higham 2008, with SciPy's modified far-apart test).
pub fn logm_superdiag_entry<F>(l1: Complex<F>, l2: Complex<F>, t12: Complex<F>) -> Complex<F>
where
    F: Float + num::FromPrimitive,
{
    let two = F::from_f64(2.0).unwrap();
    if l1 == l2 {
        t12 / l1
    } else if (l2 - l1).norm() > (l1 + l2).norm() / two {
        t12 * (l2.ln() - l1.ln()) / (l2 - l1)
    } else {
        let z = (l2 - l1) / (l2 + l1);
        let u = unwindk(l2.ln() - l1.ln());
        if u != 0 {
            t12 * two
                * (z.atanh()
                    + Complex::new(F::zero(), F::from_f64(std::f64::consts::PI).unwrap())
                        * F::from_f64(u as f64).unwrap())
                / (l2 - l1)
        } else {
            t12 * two * z.atanh() / (l2 - l1)
        }
    }
}

/// The matrix logarithm of an upper-triangular buffer (SciPy `_logm_triu`):
/// the inverse scaling and squaring on `T0` (the logm `theta` table of
/// Table (2.1), 16 entries), then the Padé partial fraction
/// `U = sum_k alpha_k (I + beta_k R)^-1 (alpha_k R)` over the degree-`m`
/// Gauss-Legendre nodes transformed to `[0, 1]` (the triangular solves
/// through the `?TRSM` builder), scaled by `2^s`, and the diagonal and
/// superdiagonal recomputation (skipped when the principal branch does not
/// exist at `T0`).
///
/// The buffer dtype carries the branch: the caller complexifies when the
/// real `T` has a negative diagonal (SciPy's `keep_it_real` lives with its
/// callers here). Returns the tight column-major logarithm. A zero
/// diagonal is an error (`logm` of a singular matrix, D10).
pub fn logm_triu<T, B>(t: &[T], ld: usize, n: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat + ScalarOfComplex,
    T::Real: Float + FromPrimitive,
    B: LapackDriverAPI<T> + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    // the theta bounds of Table (2.1); theta[0] is unused
    let theta: [T::Real; 17] = [
        T::Real::zero(),
        T::Real::from_f64(1.59e-5).unwrap(),
        T::Real::from_f64(2.31e-3).unwrap(),
        T::Real::from_f64(1.94e-2).unwrap(),
        T::Real::from_f64(6.21e-2).unwrap(),
        T::Real::from_f64(1.28e-1).unwrap(),
        T::Real::from_f64(2.06e-1).unwrap(),
        T::Real::from_f64(2.88e-1).unwrap(),
        T::Real::from_f64(3.67e-1).unwrap(),
        T::Real::from_f64(4.39e-1).unwrap(),
        T::Real::from_f64(5.03e-1).unwrap(),
        T::Real::from_f64(5.60e-1).unwrap(),
        T::Real::from_f64(6.09e-1).unwrap(),
        T::Real::from_f64(6.52e-1).unwrap(),
        T::Real::from_f64(6.89e-1).unwrap(),
        T::Real::from_f64(7.21e-1).unwrap(),
        T::Real::from_f64(7.49e-1).unwrap(),
    ];

    let (r, s, m) = inverse_squaring_helper(t, ld, n, &theta, device, false)?;

    // U = 2^s r_m(T - I) by the partial fraction expansion over the
    // Gauss-Legendre nodes, mapped from [-1, 1] to [0, 1] (SciPy's
    // `nodes = 0.5 + 0.5 * nodes; weights = 0.5 * weights`)
    let (nodes_raw, weights_raw) = gauss_legendre_nodes(m);
    let nodes: Vec<f64> = nodes_raw.iter().map(|x| 0.5 + 0.5 * x).collect();
    let weights: Vec<f64> = weights_raw.iter().map(|w| 0.5 * w).collect();
    let mut u: Vec<T> = vec![T::zero(); n * n];
    for (alpha, beta) in weights.iter().zip(nodes.iter()) {
        // the solve (I + beta R) x = alpha R in place of alpha R; a real
        // quasi form (a 2x2 block of a rotation, say) carries a non-zero
        // subdiagonal, so the solve is a general one there
        let beta_t = T::scalar_from_complex(Complex::new(T::Real::from_f64(*beta).unwrap(), T::Real::zero()));
        let mut i_plus_beta_r: Vec<T> = r.iter().map(|v| *v * beta_t).collect();
        for d in 0..n {
            *at_mut(&mut i_plus_beta_r, n, d, d) = *at(&i_plus_beta_r, n, d, d) + T::one();
        }
        let alpha_t = T::scalar_from_complex(Complex::new(T::Real::from_f64(*alpha).unwrap(), T::Real::zero()));
        let rhs: Vec<T> = r.iter().map(|&v| v * alpha_t).collect();
        let a_t = asarray_f((i_plus_beta_r, [n, n].f(), device))?.into_dim::<Ix2>();
        let mut b_t = asarray_f((rhs, [n, n].f(), device))?.into_dim::<Ix2>();
        let r_triangular = (0..n).all(|j| (0..n).all(|i| i > j || *at(&r, n, i, j) == T::zero()));
        if r_triangular {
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
        } else {
            GESV::default().a(a_t.view()).b(b_t.view_mut()).build()?.run()?;
        }
        let term = b_t.into_owned();
        for (v, w) in u.iter_mut().zip(term.raw().iter()) {
            *v = *v + *w;
        }
    }
    let two_pow_s = T::Real::from_f64(2.0).unwrap().powi(s as i32);
    let scale = T::scalar_from_complex(Complex::new(two_pow_s, T::Real::zero()));
    for v in u.iter_mut() {
        *v = *v * scale;
    }

    // the principal-branch diagonal and superdiagonal recomputation
    let has_principal_branch =
        (0..n).all(|j| at(t, ld, j, j).re() > T::Real::zero() || at(t, ld, j, j).im() != T::Real::zero());
    if has_principal_branch {
        for j in 0..n {
            let d = at(t, ld, j, j);
            let log_d = Complex::new(d.re(), d.im()).ln();
            *at_mut(&mut u, n, j, j) = T::scalar_from_complex(log_d);
        }
        for j in 0..n.saturating_sub(1) {
            let l1 = at(t, ld, j, j);
            let l2 = at(t, ld, j + 1, j + 1);
            let t12 = at(t, ld, j, j + 1);
            let f12 = logm_superdiag_entry(
                Complex::new(l1.re(), l1.im()),
                Complex::new(l2.re(), l2.im()),
                Complex::new(t12.re(), t12.im()),
            );
            *at_mut(&mut u, n, j, j + 1) = T::scalar_from_complex(f12);
        }
    }
    Ok(u)
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_unwindk() {
        // the plan's table: unwindk(1 + 4i) = 1, unwindk(2 + 0.5i) = 0
        assert_eq!(unwindk(Complex::new(1.0_f64, 4.0_f64)), 1);
        assert_eq!(unwindk(Complex::new(2.0_f64, 0.5_f64)), 0);
        assert_eq!(unwindk(Complex::new(-1.0_f64, 0.0_f64)), 0);
        assert_eq!(unwindk(Complex::new(0.0_f64, 7.0_f64)), 1);
        assert_eq!(unwindk(Complex::new(0.0_f64, -7.0_f64)), -1);
    }

    #[test]
    fn test_logm_superdiag_entry() {
        // the plan's table: logm_superdiag(2 + 0.5i, 0.3_f64 - 0.2i, 0.7_f64 + 0.1i)
        let l1 = Complex::new(2.0_f64, 0.5_f64);
        let l2 = Complex::new(0.3_f64, -0.2_f64);
        let t12 = Complex::new(0.7_f64, 0.1_f64);
        let f12 = logm_superdiag_entry(l1, l2, t12);
        let expected = Complex::new(0.7288319782714296_f64, 0.14544793673837972_f64);
        assert!((f12 - expected).norm() < 1e-14, "{f12:?}");
        // the equal-diagonal branch: t12 / l1
        let f12_eq = logm_superdiag_entry(l1, l1, t12);
        assert!((f12_eq - t12 / l1).norm() < 1e-15);
        // the far-apart branch: t12 (log l2 - log l1) / (l2 - l1)
        let far1 = Complex::new(1.0_f64, 0.0_f64);
        let far2 = Complex::new(4.0_f64, 0.0_f64);
        let f12_far = logm_superdiag_entry(far1, far2, t12);
        let expected_far = t12 * (far2.ln() - far1.ln()) / (far2 - far1);
        assert!((f12_far - expected_far).norm() < 1e-15);
    }
}
