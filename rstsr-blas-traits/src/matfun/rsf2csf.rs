//! The real-to-complex Schur form conversion: SciPy `rsf2csf`'s bottom-up
//! Givens loop over the 2x2 blocks.

use super::{at, at_mut};
use num::Complex;

/// Convert the real Schur form `T` (upper quasi-triangular, with the
/// standardized 2x2 blocks) and the Schur vectors `Z` in place to the
/// complex Schur form: SciPy's bottom-up loop `m = n - 1 .. 1`. A non-zero
/// subdiagonal entry `t[m, m - 1]` (larger than the negligible threshold
/// `eps * (|t[m-1, m-1]| + |t[m, m]|)`) is removed by the Givens rotation
/// that diagonalizes the 2x2 block, applied to `t[m-1:m+1, m-1:]` from the
/// left and to `t[:m+1, m-1:m+1]` and `z[:, m-1:m+1]` from the right.
///
/// Both buffers are contiguous column-major with their own leading
/// dimensions (the kernel contract, D13: the caller passes the raw buffers
/// of the `GEES_` result in the call order).
pub fn rsf2csf<F>(t: &mut [Complex<F>], z: &mut [Complex<F>], n: usize, ld_t: usize, ld_z: usize)
where
    F: num::Float + num::FromPrimitive,
{
    let eps = F::epsilon();
    for m in (1..n).rev() {
        let t_mm1 = *at(t, ld_t, m - 1, m - 1);
        let t_mm = *at(t, ld_t, m, m);
        let sub = *at(t, ld_t, m, m - 1);
        if sub.norm() > eps * (t_mm1.norm() + t_mm.norm()) {
            // the eigenvalues of the 2x2 block, minus t[m, m]; the +
            // imaginary-part root first (numpy's ordering for a conjugate pair)
            let (mu0, _mu1) = eigenvalues_of_complex_2x2(t_mm1, *at(t, ld_t, m - 1, m), sub, t_mm);
            let mu0 = mu0 - t_mm;
            let r = Complex::new(mu0.norm(), sub.norm()).norm();
            let c = mu0 / r;
            let s = sub / r;
            // G = [[conj(c), s], [-s, c]]
            // left: rows m-1, m of the columns m-1 .. n-1
            for j in (m - 1)..n {
                let top = *at(t, ld_t, m - 1, j);
                let bot = *at(t, ld_t, m, j);
                let new_top = c.conj() * top + s * bot;
                let new_bot = -s * top + c * bot;
                *at_mut(t, ld_t, m - 1, j) = new_top;
                *at_mut(t, ld_t, m, j) = new_bot;
            }
            // right (by G^H): rows 0 .. m+1 of the columns m-1, m
            for i in 0..(m + 1) {
                let left = *at(t, ld_t, i, m - 1);
                let right = *at(t, ld_t, i, m);
                let new_left = left * c + right * s;
                let new_right = -left * s + right * c.conj();
                *at_mut(t, ld_t, i, m - 1) = new_left;
                *at_mut(t, ld_t, i, m) = new_right;
            }
            // the Schur vectors: every row of the columns m-1, m
            for i in 0..n {
                let left = *at(z, ld_z, i, m - 1);
                let right = *at(z, ld_z, i, m);
                let new_left = left * c + right * s;
                let new_right = -left * s + right * c.conj();
                *at_mut(z, ld_z, i, m - 1) = new_left;
                *at_mut(z, ld_z, i, m) = new_right;
            }
        }
        *at_mut(t, ld_t, m, m - 1) = Complex::new(F::zero(), F::zero());
    }
}

/// The eigenvalues of a complex 2x2 block `[a b; c d]`: the two roots of
/// `x^2 - 2 m x + (a d - b c)` with `m = (a + d) / 2`; the `+` root first,
/// matching the order the conjugate pairs are reported in.
pub(crate) fn eigenvalues_of_complex_2x2<F>(
    a: Complex<F>,
    b: Complex<F>,
    c: Complex<F>,
    d: Complex<F>,
) -> (Complex<F>, Complex<F>)
where
    F: num::Float + num::FromPrimitive,
{
    let two = Complex::new(F::from_f64(2.0).unwrap(), F::zero());
    let m = (a + d) / two;
    let disc = m * m - (a * d - b * c);
    // the principal square root keeps the `+` root on the expected half
    let root = complex_sqrt(disc);
    ((m + root), (m - root))
}

/// The principal square root of a complex scalar (`num`'s `sqrt` on
/// `Complex<F>` is the principal branch already; this wrapper documents the
/// intent at the call sites).
pub(crate) fn complex_sqrt<F>(z: Complex<F>) -> Complex<F>
where
    F: num::Float,
{
    z.sqrt()
}

#[cfg(test)]
mod test {
    use super::*;

    fn col_major<const N: usize>(v: &[[f64; N]]) -> Vec<Complex<f64>> {
        // rows of real entries laid out row-major into a col-major buffer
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
    fn test_rsf2csf_scipy_docstring_3x3() {
        // A = [[0, 2, 2], [0, 1, 2], [1, 0, 1]]: schur then rsf2csf; the
        // reference pair computed with SciPy 1.18.1 (full precision)
        let t_real: Vec<Vec<f64>> = vec![
            vec![2.6589670819169946, 1.4244045756721777_f64, -1.9293343948770278],
            vec![0.0, -0.329483540958497_f64, -0.49063703822841376],
            vec![0.0, 1.3117892147840797_f64, -0.329483540958497],
        ];
        let z_real: Vec<Vec<f64>> = vec![
            vec![0.7271159090099086, -0.6015618805807624_f64, 0.33079564491817354],
            vec![0.5283942772676083, 0.7980189197912861_f64, 0.2897676507238007],
            vec![0.43829435613014156, 0.03590414303789131_f64, -0.8981141073923617],
        ];
        // column-major: t[i + j*3] = T[i][j]
        let n = 3;
        let mut t: Vec<Complex<f64>> = (0..n * n).map(|k| Complex::new(t_real[k % n][k / n], 0.0_f64)).collect();
        let mut z: Vec<Complex<f64>> = (0..n * n).map(|k| Complex::new(z_real[k % n][k / n], 0.0_f64)).collect();
        rsf2csf(&mut t, &mut z, n, n, n);

        let t2_re = [
            [2.6589670819169946, -1.6459278069146803_f64, -1.21516887151373],
            [0.0, -0.329483540958497_f64, -0.8211521765556659],
            [0.0, 0.0_f64, -0.329483540958497],
        ];
        let t2_im = [
            [0.0, 0.7431641870407133_f64, 1.0066046203353818],
            [0.0, 0.8022545575574112_f64, -1.4178802610182942e-17],
            [0.0, 0.0_f64, -0.8022545575574112],
        ];
        let z2_re = [
            [0.7271159090099086, 0.2822039309633517_f64, 0.5131963797757693],
            [0.5283942772676083, 0.24720268043583152_f64, -0.680795166465797],
            [0.43829435613014156, -0.7661870265023007_f64, -0.030630059551327294],
        ];
        let z2_im = [
            [0.0, -0.3138569291140597_f64, -0.172588238433742],
            [0.0, 0.4163557825486023_f64, -0.15118242686017014],
            [0.0, 0.018732510220669858_f64, 0.4685791185240134],
        ];
        for j in 0..3 {
            for i in 0..3 {
                let ti = t[i + j * 3];
                let zi = z[i + j * 3];
                assert!(
                    (ti.re - t2_re[i][j]).abs() < 1e-15 && (ti.im - t2_im[i][j]).abs() < 1e-15,
                    "t[{i}, {j}] = {ti:?}"
                );
                assert!(
                    (zi.re - z2_re[i][j]).abs() < 1e-15 && (zi.im - z2_im[i][j]).abs() < 1e-15,
                    "z[{i}, {j}] = {zi:?}"
                );
            }
        }
    }

    #[test]
    fn test_rsf2csf_strictly_triangular_untouched() {
        // a strictly upper triangular form has no 2x2 blocks: the loop only
        // zeroes the (already zero) subdiagonal
        let mut t = col_major(&[[1.0, 0.0_f64, 2.0], [0.0, 0.0_f64, 3.0], [0.0, 0.0_f64, 0.0]]);
        let mut z: Vec<Complex<f64>> = (0..9)
            .map(|k| if k % 4 == 0 { Complex::new(1.0_f64, 0.0_f64) } else { Complex::new(0.0_f64, 0.0_f64) })
            .collect();
        let t_before = t.clone();
        let z_before = z.clone();
        rsf2csf(&mut t, &mut z, 3, 3, 3);
        assert_eq!(t, t_before);
        assert_eq!(z, z_before);
    }

    #[test]
    fn test_rsf2csf_diagonalizes_the_block() {
        // the standardized block [0.3 -8; 2 0.3] inside an identity
        // background: after the conversion the block carries 0.3 +- 4i on
        // the diagonal and the subdiagonal is exactly zero
        let mut t = col_major(&[[0.3, -8.0_f64, 0.0_f64], [2.0_f64, 0.3_f64, 0.0_f64], [0.0_f64, 0.0_f64, 1.0_f64]]);
        let mut z: Vec<Complex<f64>> = vec![Complex::new(0.0_f64, 0.0_f64); 9];
        for k in 0..3 {
            z[k + k * 3] = Complex::new(1.0_f64, 0.0_f64);
        }
        rsf2csf(&mut t, &mut z, 3, 3, 3);
        // the pair lands as diag(0.3 + 4i, 0.3 - 4i) (mu0 = the + root)
        assert!((t[0].re - 0.3_f64).abs() < 1e-14, "t[0] = {:?}", t[0]);
        assert!((t[0].im - 4.0_f64).abs() < 1e-14, "t[0] = {:?}", t[0]);
        assert!((t[4].re - 0.3_f64).abs() < 1e-14, "t[4] = {:?}", t[4]);
        assert!((t[4].im + 4.0_f64).abs() < 1e-14, "t[4] = {:?}", t[4]);
        // the subdiagonal is exactly zero
        assert!(t[1].re.abs() < 1e-14 && t[1].im.abs() < 1e-14);
        // the background entry survives the rotation of rows/cols 0..2
        assert!((t[8].re - 1.0_f64).abs() < 1e-14 && t[8].im.abs() < 1e-14);
    }
}
