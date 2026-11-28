//! The recursive Schur square root of a (quasi-)triangular buffer, and the
//! real-to-complex Schur conversion of the `sqrtm` negative-spectrum branch.

use crate::prelude::*;
use num::{Complex, FromPrimitive};
use rstsr_core::prelude_dev::*;

use super::rsf2csf::rsf2csf;
use super::{at, at_mut, trsyl_block};

/// The real 2x2 closed forms of the Schur square root: the triangular case
/// (`c == 0`: the all-zero block, the `inf` no-root case, the diagonal
/// square roots) and the complex-pair case (the standardized block
/// `[theta, -mu; mu, theta]`, written by the closed form of [Higham 1987]).
pub fn sqrtm_2x2_real<T>(t: &mut [T], ld: usize)
where
    T: BlasFloat + num::complex::ComplexFloat + Copy,
    T::Real: num::Float,
{
    let zero = <T as num::Zero>::zero();
    let two = <T as num::One>::one() + <T as num::One>::one();
    let a = *at(t, ld, 0, 0);
    let c = *at(t, ld, 1, 0);
    let b = *at(t, ld, 0, 1);
    let d = *at(t, ld, 1, 1);
    if c == zero {
        // triangular 2x2 block
        if a == zero && d == zero && b == zero {
            return;
        }
        if a == zero && d == zero {
            *at_mut(t, ld, 0, 1) = <T as num::One>::one() * <T::Real as num::Float>::infinity();
            return;
        }
        let sa = <T as num::complex::ComplexFloat>::sqrt(a);
        let sd = <T as num::complex::ComplexFloat>::sqrt(d);
        *at_mut(t, ld, 0, 0) = sa;
        *at_mut(t, ld, 1, 1) = sd;
        *at_mut(t, ld, 0, 1) = b / (sa + sd);
    } else {
        // complex eigenvalues (the standardized block: a == d, b * c < 0)
        let theta = a;
        let mu = <T as num::complex::ComplexFloat>::sqrt(zero - b * c);
        if theta == zero && mu == zero {
            return;
        }
        // hypot(theta, mu) by the direct form (the block values are bounded
        // by the eigenvalue scale, so the squares do not overflow)
        let hyp = (theta * theta + mu * mu).sqrt();
        // the sign of theta through `re` (the identity on a real storage)
        let alpha = if <T::Real as num::Float>::signum(<T as num::complex::ComplexFloat>::re(theta))
            > <T::Real as num::Zero>::zero()
        {
            ((theta + hyp) / two).sqrt()
        } else {
            mu / ((zero - theta + hyp) * two).sqrt()
        };
        *at_mut(t, ld, 0, 0) = alpha;
        *at_mut(t, ld, 0, 1) = b / (two * alpha);
        *at_mut(t, ld, 1, 0) = c / (two * alpha);
        *at_mut(t, ld, 1, 1) = alpha;
    }
}

/// The complex triangular 2x2 case of the Schur square root (the complex
/// Schur form has no 2x2 blocks): principal square roots on the diagonal,
/// the off-diagonal divided by their sum.
pub fn sqrtm_2x2_complex<T>(t: &mut [T], ld: usize)
where
    T: BlasFloat + num::complex::ComplexFloat + Copy,
    T::Real: num::Float,
{
    let a = *at(t, ld, 0, 0);
    let c = *at(t, ld, 1, 0);
    let b = *at(t, ld, 0, 1);
    let d = *at(t, ld, 1, 1);
    // the both-singular block: the (0, 1) entry has no root (SciPy fills inf)
    if a == <T as num::Zero>::zero() && d == <T as num::Zero>::zero() && c == <T as num::Zero>::zero() {
        *at_mut(t, ld, 0, 1) = <T as num::One>::one() * <T::Real as num::Float>::infinity();
        return;
    }
    let sa = <T as num::complex::ComplexFloat>::sqrt(a);
    let sd = <T as num::complex::ComplexFloat>::sqrt(d);
    *at_mut(t, ld, 0, 0) = sa;
    *at_mut(t, ld, 1, 1) = sd;
    *at_mut(t, ld, 0, 1) = b / (sa + sd);
}

/// The recursive square root of a real Schur form (upper quasi-triangular,
/// column-major buffer): 1x1 `sqrt`, the 2x2 closed forms
/// ([`sqrtm_2x2_real`]), the recursive split that never cuts a 2x2 block,
/// and `?TRSYL` through its builder for the off-diagonal block (the
/// `scale` applied to the solved block). The `n == 3` both-singular guard
/// writes `inf` where the Sylvester solve would produce garbage. Returns
/// whether any Sylvester solve reported a nonzero `info` (the
/// ill-conditioned flag).
pub fn sqrtm_recursion<T, B>(t: &mut [T], ld: usize, n: usize, device: &B) -> Result<bool>
where
    T: BlasFloat + num::complex::ComplexFloat + Copy,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    if n == 1 {
        *at_mut(t, ld, 0, 0) = <T as num::complex::ComplexFloat>::sqrt(*at(t, ld, 0, 0));
        return Ok(false);
    } else if n == 2 {
        sqrtm_2x2_real(t, ld);
        return Ok(false);
    }

    // recursion: never cut a 2x2 block
    let mut halfn = n / 2;
    if *at(t, ld, halfn - 1, halfn) != <T as num::Zero>::zero() {
        halfn += 1;
    }
    let otherhalfn = n - halfn;

    let i1 = sqrtm_recursion(t, ld, halfn, device)?;
    let i2 = sqrtm_recursion(&mut t[halfn * (ld + 1)..], ld, otherhalfn, device)?;

    // when n == 3, the Sylvester equation is 1x2 or 2x1; if both sides have
    // a zero diagonal, ?TRSYL produces garbage instead of inf — set inf so
    // it propagates
    let sylvester12 = n == 3 && halfn == 1;
    let sylvester21 = n == 3 && halfn == 2;
    let info;
    let inf_t = <T as num::One>::one() * <T::Real as num::Float>::infinity();
    let zero = <T as num::Zero>::zero();
    if sylvester12 && *at(t, ld, 0, 0) == zero && (*at(t, ld, 1, 1) == zero || *at(t, ld, 2, 2) == zero) {
        *at_mut(t, ld, 0, 1) = inf_t;
        *at_mut(t, ld, 0, 2) = inf_t;
        info = true;
    } else if sylvester21 && *at(t, ld, 2, 2) == zero && (*at(t, ld, 0, 0) == zero || *at(t, ld, 1, 1) == zero) {
        *at_mut(t, ld, 0, 2) = inf_t;
        *at_mut(t, ld, 1, 2) = inf_t;
        info = true;
    } else {
        // solve R11 X + X R22 = T12 through the builder on owned copies
        let (x, scale, info_trsyl) = sylvester_of_blocks(t, ld, halfn, otherhalfn, device)?;
        info = info_trsyl != 0;
        for j in 0..otherhalfn {
            for i in 0..halfn {
                *at_mut(t, ld, i, halfn + j) = x[i + j * halfn] * scale;
            }
        }
    }
    Ok(i1 || i2 || info)
}

/// The recursive square root of a complex upper-triangular Schur form
/// (column-major buffer): the complex counterpart of [`sqrtm_recursion`]
/// (the complex Schur form has no 2x2 blocks, so the split never meets one).
pub fn sqrtm_recursion_complex<T, B>(t: &mut [T], ld: usize, n: usize, device: &B) -> Result<bool>
where
    T: BlasFloat + num::complex::ComplexFloat + Copy,
    T::Real: num::Float + num::Zero + num::FromPrimitive,
    B: LapackDriverAPI<T>,
{
    let inf_t = <T as num::One>::one() * <T::Real as num::Float>::infinity();
    if n == 1 {
        *at_mut(t, ld, 0, 0) = num::complex::ComplexFloat::sqrt(*at(t, ld, 0, 0));
        return Ok(false);
    } else if n == 2 {
        sqrtm_2x2_complex(t, ld);
        return Ok(false);
    }

    let halfn = n / 2;
    let otherhalfn = n - halfn;

    let i1 = sqrtm_recursion_complex(t, ld, halfn, device)?;
    let i2 = sqrtm_recursion_complex(&mut t[halfn * (ld + 1)..], ld, otherhalfn, device)?;

    // the n == 3 guard (halfn is always 1 without 2x2 blocks)
    let info;
    let t11 = *at(t, ld, 0, 0);
    let t22_mid = *at(t, ld, 1, 1);
    let t22 = *at(t, ld, 2, 2);
    if n == 3
        && <T as num::complex::ComplexFloat>::abs(t11) == <T::Real as num::Zero>::zero()
        && (<T as num::complex::ComplexFloat>::abs(t22) == <T::Real as num::Zero>::zero()
            || <T as num::complex::ComplexFloat>::abs(t22_mid) == <T::Real as num::Zero>::zero())
    {
        *at_mut(t, ld, 0, 1) = inf_t;
        *at_mut(t, ld, 0, 2) = inf_t;
        info = true;
    } else {
        let (x, scale, info_trsyl) = sylvester_of_blocks(t, ld, halfn, otherhalfn, device)?;
        info = info_trsyl != 0;
        for j in 0..otherhalfn {
            for i in 0..halfn {
                *at_mut(t, ld, i, halfn + j) = x[i + j * halfn] * scale;
            }
        }
    }
    Ok(i1 || i2 || info)
}

/// Extract and solve `R11 X + X R22 = C12` for the off-diagonal block of
/// the recursion through the shared `?TRSYL` helper.
fn sylvester_of_blocks<T, B>(
    t: &[T],
    ld: usize,
    halfn: usize,
    otherhalfn: usize,
    device: &B,
) -> Result<(Vec<T>, T::Real, blas_int)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let (n1, n2) = (halfn, otherhalfn);
    let a: Vec<T> = (0..n1 * n1).map(|k| t[(k % n1) + (k / n1) * ld]).collect();
    let b: Vec<T> = (0..n2 * n2).map(|k| t[halfn * (ld + 1) + (k % n2) + (k / n2) * ld]).collect();
    let c: Vec<T> = (0..n1 * n2).map(|k| t[(k % n1) + (halfn + k / n1) * ld]).collect();
    trsyl_block(&a, n1, &b, n2, &c, device)
}

/// The `sqrtm` complex branch: convert the real Schur form `T` and its
/// Schur vectors `Z` to the complex Schur form (the zebra copy of the real
/// buffers into fresh complex ones, then the [`rsf2csf`] block loop), and
/// return the fresh complex buffers. The `Z` conversion runs only when the
/// Schur vectors are present (the triangular shortcut has none).
pub fn real_schur_to_complex<T>(
    t_real: &[T],
    z_real: Option<&[T]>,
    ld_t: usize,
    ld_z: usize,
    n: usize,
) -> (Vec<Complex<T>>, Vec<Complex<T>>)
where
    T: num::Float + FromPrimitive,
{
    let zero = T::zero();
    let mut t: Vec<Complex<T>> = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            t.push(Complex::new(*at(t_real, ld_t, i, j), zero));
        }
    }
    // the Schur vectors are converted when present (the triangular shortcut
    // has none); rsf2csf touches the whole pair, so a placeholder buffer
    // stands in for the absent Z
    let mut z: Vec<Complex<T>> = vec![Complex::new(zero, zero); n * n];
    if let Some(z_real) = z_real {
        for j in 0..n {
            for i in 0..n {
                z[i + j * n] = Complex::new(*at(z_real, ld_z, i, j), zero);
            }
        }
    }
    rsf2csf(&mut t, &mut z, n, n, n);
    (t, z)
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_sqrtm_2x2_real_triangular() {
        // the triangular 2x2 closed form: R^2 = T
        let mut t = vec![4.0, 0.0_f64, 6.0_f64, 9.0];
        sqrtm_2x2_real(&mut t, 2);
        let (r00, r01, r11) = (t[0], t[2], t[3]);
        assert!((r00 * r00 - 4.0_f64).abs() < 1e-15);
        assert!((r00 * r01 + r01 * r11 - 6.0_f64).abs() < 1e-14);
        assert!((r11 * r11 - 9.0_f64).abs() < 1e-15);
        // the no-root case: [[0, 1], [0, 0]] fills the off-diagonal with inf
        let mut t = vec![0.0, 0.0_f64, 1.0_f64, 0.0];
        sqrtm_2x2_real(&mut t, 2);
        assert!(t[2].is_infinite() && t[2] > 0.0_f64);
        // the all-zero block stays zero
        let mut t = vec![0.0; 4];
        sqrtm_2x2_real(&mut t, 2);
        assert!(t.iter().all(|&x| x == 0.0_f64));
    }

    #[test]
    fn test_sqrtm_2x2_real_complex_pair() {
        // the standardized block [0.3 -8; 2 0.3]: R^2 = T to 1e-14
        // (the plan's kernel table: residual <= 1e-15 for (0.3_f64, 2, -8))
        let mut t = vec![0.3, 2.0_f64, -8.0_f64, 0.3];
        sqrtm_2x2_real(&mut t, 2);
        let (alpha, upper, lower) = (t[0], t[2], t[1]);
        let rr00 = alpha * alpha + upper * lower;
        let rr01 = alpha * upper + upper * alpha;
        let rr10 = lower * alpha + alpha * lower;
        let rr11 = lower * upper + alpha * alpha;
        assert!((rr00 - 0.3_f64).abs() < 1e-15, "{rr00}");
        assert!((rr01 + 8.0_f64).abs() < 1e-15, "{rr01}");
        assert!((rr10 - 2.0_f64).abs() < 1e-15, "{rr10}");
        assert!((rr11 - 0.3_f64).abs() < 1e-15, "{rr11}");
        // the pair with a negative diagonal block (-0.3_f64, 2, -8): the
        // alternative alpha formula
        let mut t = vec![-0.3_f64, 2.0_f64, -8.0_f64, -0.3];
        sqrtm_2x2_real(&mut t, 2);
        let (alpha, upper, lower) = (t[0], t[2], t[1]);
        let rr00 = alpha * alpha + upper * lower;
        let rr01 = alpha * upper + upper * alpha;
        let rr10 = lower * alpha + alpha * lower;
        let rr11 = lower * upper + alpha * alpha;
        assert!((rr00 + 0.3_f64).abs() < 1e-15, "{rr00}");
        assert!((rr01 + 8.0_f64).abs() < 1e-15, "{rr01}");
        assert!((rr10 - 2.0_f64).abs() < 1e-15, "{rr10}");
        assert!((rr11 + 0.3_f64).abs() < 1e-15, "{rr11}");
    }

    #[test]
    fn test_sqrtm_2x2_complex_triangular() {
        // the complex triangular case: [[i, 2], [0, -i]] squares to itself
        let i = Complex::new(0.0_f64, 1.0_f64);
        let mut t = vec![i, Complex::new(0.0_f64, 0.0_f64), Complex::new(2.0_f64, 0.0_f64), -i];
        sqrtm_2x2_complex(&mut t, 2);
        let (r00, r01, r11) = (t[0], t[2], t[3]);
        let rr00 = r00 * r00;
        let rr01 = r00 * r01 + r01 * r11;
        let rr11 = r11 * r11;
        assert!((rr00 - i).norm() < 1e-15);
        assert!((rr01 - Complex::new(2.0_f64, 0.0_f64)).norm() < 1e-14);
        assert!((rr11 + i).norm() < 1e-15);
        // the both-singular block: the (0, 1) entry gets inf (SciPy's rule)
        let mut t = vec![Complex::new(0.0_f64, 0.0_f64); 4];
        sqrtm_2x2_complex(&mut t, 2);
        // t is col-major 2x2: the (0, 1) entry sits at index 2
        assert!(
            t[0] == Complex::new(0.0_f64, 0.0_f64)
                && t[3] == Complex::new(0.0_f64, 0.0_f64)
                && t[1] == Complex::new(0.0_f64, 0.0_f64)
        );
        assert!(t[2].re.is_infinite());
    }

    #[test]
    fn test_real_schur_to_complex_diagonalizes_the_block() {
        // the standardized block [0.3 -8; 2 0.3]: the complex form carries
        // 0.3 +- 4i on the diagonal and the subdiagonal is exactly zero
        let t_real = vec![0.3_f64, 2.0_f64, -8.0_f64, 0.3_f64];
        let (t, _z) = real_schur_to_complex(&t_real, None, 2, 2, 2);
        // the pair lands as diag(0.3 + 4i, 0.3 - 4i) (mu0 = the + root)
        assert!((t[0].re - 0.3_f64).abs() < 1e-14, "t[0] = {:?}", t[0]);
        assert!((t[0].im - 4.0_f64).abs() < 1e-14, "t[0] = {:?}", t[0]);
        assert!((t[3].re - 0.3_f64).abs() < 1e-14, "t[3] = {:?}", t[3]);
        assert!((t[3].im + 4.0_f64).abs() < 1e-14, "t[3] = {:?}", t[3]);
        assert!(t[1].re.abs() < 1e-14_f64 && t[1].im.abs() < 1e-14_f64);
    }
}
