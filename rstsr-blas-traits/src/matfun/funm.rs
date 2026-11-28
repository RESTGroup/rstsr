//! The Parlett recurrence of `funm`, and the realness test of the result.

use num::{Complex, Float, Zero};

use super::{at, at_mut};

/// The Parlett recurrence on a complex upper-triangular buffer (SciPy
/// `_funm_loops`, algorithm 9.1.1 / 11.1.1 of Golub & Van Loan): the
/// diagonal carries `f(diag T)`, and every superdiagonal entry solves the
/// divided difference `f[i, j] = (t[i, j] (F[j, j] - F[i, i]) + row-column
/// products) / (t[j, j] - t[i, i])`; the division is **skipped** when the
/// denominator is zero (a defective diagonal — the entry keeps its
/// pre-division value, SciPy's silent inaccuracy, D10).
pub fn parlett_recurrence<F, Func>(
    f: &mut [Complex<F>],
    t: &[Complex<F>],
    ld_f: usize,
    ld_t: usize,
    n: usize,
    func: &Func,
) where
    F: Float,
    Func: Fn(&Complex<F>) -> Complex<F>,
{
    for j in 0..n {
        let d = at(t, ld_t, j, j);
        *at_mut(f, ld_f, j, j) = func(d);
    }
    for p in 1..n {
        for i in 1..(n - p + 1) {
            let j = i + p;
            // s = T[i, j] (F[j, j] - F[i, i]) + sum_k T[i, k] F[k, j]
            //     - sum_k F[i, k] T[k, j], k in i + 1 .. j
            let mut s = *at(t, ld_t, i - 1, j - 1) * (*at(f, ld_f, j - 1, j - 1) - *at(f, ld_f, i - 1, i - 1));
            for k in i..(j - 1) {
                s = s + *at(t, ld_t, i - 1, k) * *at(f, ld_f, k, j - 1)
                    - *at(f, ld_f, i - 1, k) * *at(t, ld_t, k, j - 1);
            }
            let den = *at(t, ld_t, j - 1, j - 1) - *at(t, ld_t, i - 1, i - 1);
            if den != Complex::zero() {
                s = s / den;
            }
            *at_mut(f, ld_f, i - 1, j - 1) = s;
        }
    }
}

/// The realness test of SciPy's `_maybe_real`: a complex result with every
/// imaginary part within `tol` of zero is reported as real. The tolerance is
/// SciPy's `eps * 1e6` for double and `feps * 1e3` for single (`feps`
/// double here, the single precision epsilon; D5).
pub fn maybe_real<F>(im_max: F, is_double: bool) -> bool
where
    F: Float + num::FromPrimitive,
{
    let tol = F::epsilon() * F::from_f64(if is_double { 1e6 } else { 1e3 }).unwrap();
    im_max <= tol
}

#[cfg(test)]
mod test {
    use super::*;

    fn col_major(v: &[&[f64]]) -> Vec<Complex<f64>> {
        let n = v.len();
        let mut buf = vec![Complex::new(0.0_f64, 0.0_f64); n * n];
        for (i, row) in v.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                buf[i + j * n] = Complex::new(x, 0.0_f64);
            }
        }
        buf
    }

    #[test]
    fn test_parlett_recurrence_x_squared() {
        // funm of the triangular [[1, 3], [0, 4]] with x^2 is [[1, 5], [0, 16]]
        let t = col_major(&[&[1.0, 3.0], &[0.0, 4.0]]);
        let mut f: Vec<Complex<f64>> = vec![Complex::zero(); 4];
        parlett_recurrence(&mut f, &t, 2, 2, 2, &|z: &Complex<f64>| z * z);
        assert!((f[0].re - 1.0_f64).abs() < 1e-15 && f[0].im.abs() < 1e-15);
        // the divided difference of x^2 on the superdiagonal: 1·3 + 3·4 = 15
        assert!((f[2].re - 15.0_f64).abs() < 1e-14 && f[2].im.abs() < 1e-14);
        assert!((f[3].re - 16.0_f64).abs() < 1e-15);
    }

    #[test]
    fn test_parlett_recurrence_defective_diagonal() {
        // [[1, 1], [0, 1]] with exp: the denominator vanishes, the division
        // is skipped and the entry keeps its pre-division value — SciPy's
        // documented wrong value [[e, 0], [0, e]]
        let e = std::f64::consts::E;
        let t = col_major(&[&[1.0, 1.0], &[0.0, 1.0]]);
        let mut f: Vec<Complex<f64>> = vec![Complex::zero(); 4];
        parlett_recurrence(&mut f, &t, 2, 2, 2, &|z: &Complex<f64>| z.exp());
        assert!((f[0].re - e).abs() < 1e-14);
        assert!(f[2].re.abs() < 1e-15);
        assert!((f[3].re - e).abs() < 1e-14);
    }

    #[test]
    fn test_parlett_recurrence_matches_expm_4x4() {
        // the plan's kernel table: a 4x4 complex triangular T with exp --
        // ||F - expm(T)|| <= 1.5e-14; the fixture (a NumPy rng(8)/rng(9)
        // upper triangular buffer with the diagonal + 3) and the reference
        // recorded from scipy.linalg.expm on the same buffer
        let re = [
            [1.261733601503118, -1.3366427931811324_f64, -1.361106708564987_f64, -0.35161713127840977],
            [0.0, 2.811102803915392_f64, -0.957229228096346_f64, 0.8936001849299788],
            [0.0, 0.0_f64, 3.7674701130947077_f64, -0.053029778757267734],
            [0.0, 0.0_f64, 0.0_f64, 3.610351145830187],
        ];
        let im = [
            [0.6971630640171234, 0.2428499070790021_f64, -1.656345427042233_f64, 0.656104877556666],
            [0.0, 1.047388996992101_f64, 0.4304857455543092_f64, 0.25093256908418204],
            [0.0, 0.0_f64, -0.532552427456725_f64, 1.4104234840116703],
            [0.0, 0.0_f64, 0.0_f64, 1.7777805269753828],
        ];
        let n = 4;
        // column-major: t[i + j*n] = T[i][j]
        let t: Vec<Complex<f64>> = (0..n * n).map(|k| Complex::new(re[k % n][k / n], im[k % n][k / n])).collect();
        let mut f: Vec<Complex<f64>> = vec![Complex::zero(); n * n];
        parlett_recurrence(&mut f, &t, n, n, n, &|z: &Complex<f64>| z.exp());
        // fp(F) = -55.57421395153691_f64 + 21.366966346957405i -- the
        // fingerprint runs over the row-major flattening (the validator's
        // order), not the column-major storage
        let re_f: Vec<f64> = (0..n * n).map(|k| f[(k / n) + (k % n) * n].re).collect();
        let im_f: Vec<f64> = (0..n * n).map(|k| f[(k / n) + (k % n) * n].im).collect();
        let fp_re: f64 = re_f.iter().enumerate().map(|(k, &v)| v * (k as f64).cos()).sum();
        let fp_im: f64 = im_f.iter().enumerate().map(|(k, &v)| v * (k as f64).cos()).sum();
        assert!((fp_re - -55.57421395153691_f64).abs() < 1e-10, "fp_re = {fp_re}");
        assert!((fp_im - 21.366966346957405_f64).abs() < 1e-10, "fp_im = {fp_im}");
        // the upper-triangular structure survives
        for j in 0..n {
            for i in (j + 1)..n {
                assert!(f[i + j * n].norm() < 1e-14);
            }
        }
    }

    #[test]
    fn test_maybe_real() {
        // the double tolerance is eps * 1e6 (~2.2e-10), the single one eps * 1e3
        assert!(maybe_real(2.2e-10_f64, true));
        assert!(!maybe_real(1e-9_f64, true));
        assert!(maybe_real(1e-4_f32, false));
        assert!(!maybe_real(2e-4_f32, false));
    }
}
