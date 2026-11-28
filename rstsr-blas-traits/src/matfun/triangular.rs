//! Shape predicates and the spectrum of a (quasi-)triangular buffer.

use num::complex::ComplexFloat;
use num::Complex;

use super::at;
use crate::blas_scalar::BlasFloat;

/// Whether every entry below the first subdiagonal is exactly zero (the
/// real Schur form's shape; the diagonal may carry 2x2 blocks).
pub fn is_quasi_upper_triangular<T>(t: &[T], n: usize, ld: usize) -> bool
where
    T: ComplexFloat,
{
    for j in 0..n {
        for i in (j + 2)..n {
            if *at(t, ld, i, j) != T::zero() {
                return false;
            }
        }
    }
    true
}

/// Whether every entry below the diagonal is exactly zero (strict).
pub fn is_upper_triangular<T>(t: &[T], n: usize, ld: usize) -> bool
where
    T: ComplexFloat,
{
    for j in 0..n {
        for i in (j + 1)..n {
            if *at(t, ld, i, j) != T::zero() {
                return false;
            }
        }
    }
    true
}

/// Whether the first subdiagonal carries a non-zero entry (a 2x2 block).
pub fn has_2x2_blocks<T>(t: &[T], n: usize, ld: usize) -> bool
where
    T: ComplexFloat,
{
    (0..n.saturating_sub(1)).any(|j| *at(t, ld, j + 1, j) != T::zero())
}

/// Spectrum of a real quasi-upper-triangular buffer: the diagonal entries of
/// the 1x1 blocks, and the closed form of each 2x2 block — the general real
/// 2x2 eigenvalues `m ± i sqrt(-p)` with `m = (a + d) / 2`,
/// `p = ((a - d) / 2)^2 + b c` (the same values `?LANV2` returns, reduced to
/// the standardized block `a ± sqrt(-b c) i` when `a == d`, D17; real roots
/// `m ± sqrt(p)` when `p >= 0`). The pair is reported as
/// `(m - im, m + im)` — `?LANV2`'s order.
pub fn spectrum_of_real_quasi_triangular<T>(t: &[T], n: usize, ld: usize) -> Vec<Complex<T>>
where
    T: num::Float,
{
    let mut spectrum = Vec::with_capacity(n);
    let mut j = 0;
    while j < n {
        if j == n - 1 || *at(t, ld, j + 1, j) == T::zero() {
            spectrum.push(Complex::new(*at(t, ld, j, j), T::zero()));
            j += 1;
        } else {
            let a = *at(t, ld, j, j);
            let b = *at(t, ld, j, j + 1);
            let c = *at(t, ld, j + 1, j);
            let d = *at(t, ld, j + 1, j + 1);
            let (lower, upper) = eigenvalues_of_real_2x2(a, b, c, d);
            spectrum.push(lower);
            spectrum.push(upper);
            j += 2;
        }
    }
    spectrum
}

/// Whether the buffer can stand in as its own Schur form for the
/// matrix-function shortcut (D8): strictly triangular for a complex form;
/// strictly triangular or quasi-triangular with every 2x2 block
/// standardized (equal diagonals, `b c < 0` — the complex-pair form `?GEES`
/// returns) for a real one. A quasi-triangular input with real-eigenvalue
/// blocks still takes `?GEES`: the kernels' 2x2 closed forms assume the
/// standardized block.
pub fn is_schur_form<T>(t: &[T], n: usize, ld: usize) -> bool
where
    T: BlasFloat,
    T::Real: num::Float,
    Complex<T::Real>: From<T>,
{
    let real_form = core::mem::size_of::<T>() == core::mem::size_of::<T::Real>();
    if !is_quasi_upper_triangular(t, n, ld) {
        return false;
    }
    let zero = <T as num::Zero>::zero();
    let zero_r = <T::Real as num::Zero>::zero();
    let mut j = 0;
    while j < n {
        if j == n - 1 || *at(t, ld, j + 1, j) == zero {
            j += 1;
        } else if !real_form {
            // a complex Schur form is strictly triangular
            return false;
        } else {
            // the block must be standardized: a == d, b c < 0
            let a = <Complex<T::Real> as From<T>>::from(*at(t, ld, j, j));
            let d = <Complex<T::Real> as From<T>>::from(*at(t, ld, j + 1, j + 1));
            let bc = <Complex<T::Real> as From<T>>::from(*at(t, ld, j, j + 1))
                * <Complex<T::Real> as From<T>>::from(*at(t, ld, j + 1, j));
            if a != d || bc.re == zero_r || bc.re > zero_r {
                return false;
            }
            j += 2;
        }
    }
    true
}

/// The eigenvalues of a real 2x2 block `[a b; c d]`: `m ± sqrt(m^2 - a d + b
/// c)` with `m = (a + d) / 2` — the conjugate pair `m ± i sqrt(-p)` for
/// `p = ((a - d) / 2)^2 + b c < 0`, the real roots `m ± sqrt(p)` otherwise.
/// Returns the lower root first (`?LANV2`'s order).
pub(crate) fn eigenvalues_of_real_2x2<T>(a: T, b: T, c: T, d: T) -> (Complex<T>, Complex<T>)
where
    T: num::Float,
{
    let two = T::one() + T::one();
    let m = (a + d) / two;
    let p = ((a - d) / two) * ((a - d) / two) + b * c;
    if p < T::zero() {
        let im = (-p).sqrt();
        (Complex::new(m, -im), Complex::new(m, im))
    } else {
        let root = p.sqrt();
        (Complex::new(m - root, T::zero()), Complex::new(m + root, T::zero()))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::matfun::at_mut;

    #[test]
    fn test_triangular_predicates() {
        let t = vec![1.0, 0.0_f64, 0.0_f64, 2.0_f64, 3.0_f64, 0.0_f64, 4.0_f64, 5.0_f64, 6.0];
        assert!(is_upper_triangular(&t, 3, 3));
        assert!(is_quasi_upper_triangular(&t, 3, 3));
        assert!(!has_2x2_blocks(&t, 3, 3));
        // a non-zero subdiagonal entry: quasi-triangular with a 2x2 block
        let q = vec![1.0, 2.0_f64, 0.0_f64, 3.0_f64, 4.0_f64, 0.0_f64, 0.0_f64, 7.0_f64, 8.0];
        assert!(!is_upper_triangular(&q, 3, 3));
        assert!(is_quasi_upper_triangular(&q, 3, 3));
        assert!(has_2x2_blocks(&q, 3, 3));
        // a zero below the first subdiagonal breaks quasi-triangularity
        let bad = vec![1.0, 2.0_f64, 5.0_f64, 3.0_f64, 4.0_f64, 0.0_f64, 0.0_f64, 7.0_f64, 8.0];
        assert!(!is_quasi_upper_triangular(&bad, 3, 3));
        // a padded leading dimension
        let mut padded = vec![0.0; 3 * 5];
        for j in 0..3 {
            for i in 0..3 {
                *at_mut(&mut padded, 5, i, j) = t[i + j * 3];
            }
        }
        assert!(is_upper_triangular(&padded, 3, 5));
    }

    #[test]
    fn test_spectrum_of_real_quasi_triangular() {
        // the standardized 2x2 block [0.3 -8; 2 0.3]: 0.3_f64 ± 4i
        let t = vec![0.3_f64, 2.0_f64, -8.0_f64, 0.3_f64];
        let spectrum = spectrum_of_real_quasi_triangular(&t, 2, 2);
        assert_eq!(spectrum.len(), 2);
        assert!((spectrum[0].re - 0.3_f64).abs() < 1e-15 && (spectrum[0].im + 4.0_f64).abs() < 1e-15);
        assert!((spectrum[1].re - 0.3_f64).abs() < 1e-15 && (spectrum[1].im - 4.0_f64).abs() < 1e-15);
        // a non-standardized block: eigenvalues of [1 2; 3 4] (real, distinct)
        let m = vec![1.0, 3.0_f64, 2.0_f64, 4.0];
        let spectrum = spectrum_of_real_quasi_triangular(&m, 2, 2);
        let r = (5.0_f64 + 33.0_f64.sqrt()) / 2.0_f64;
        assert!((spectrum[1].re - r).abs() < 1e-15 && spectrum[1].im.abs() < 1e-15);
        assert!((spectrum[0].re - (5.0_f64 - r)).abs() < 1e-15);
        // a diagonal matrix
        let d = vec![1.0, 0.0_f64, 0.0_f64, -2.0];
        let spectrum = spectrum_of_real_quasi_triangular(&d, 2, 2);
        assert_eq!(spectrum.len(), 2);
        assert!(spectrum[0].re == 1.0_f64 && spectrum[1].re == -2.0_f64);
    }
}
