//! The blocked triangular square root: SciPy `_sqrtm_triu` with the
//! within-block loop in Rust and the between-block Sylvester solves through
//! the `?TRSYL` builder.

use crate::prelude::*;
use num::complex::ComplexFloat;
use rstsr_core::prelude_dev::*;

use super::{at, at_mut, matmul_tight, trsyl_block};

/// The square root of an upper-triangular matrix (column-major buffer):
/// SciPy's blocked algorithm (block size 64). The within-block recursion
/// resolves the 1x1 and 2x2 cases; the between-block bands go through
/// `?TRSYL` (`R_ii X + X R_jj = S`, the solution scaled). The diagonal of
/// the input must be in the principal branch for the buffer's dtype — the
/// caller complexifies when a real buffer carries a negative diagonal
/// (SciPy's `keep_it_real` cast lives with its callers here).
///
/// Returns the tight column-major root. An error means no square root
/// exists (a zero diagonal sum inside a block: `sqrt(a) + sqrt(d) == 0`
/// with a non-zero off-diagonal remainder).
pub fn sqrtm_triu<T, B>(t: &[T], ld: usize, n: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let zero = T::zero();
    let mut r: Vec<T> = vec![zero; n * n];
    // R = diag(sqrt(diag))
    for j in 0..n {
        *at_mut(&mut r, n, j, j) = ComplexFloat::sqrt(*at(t, ld, j, j));
    }

    // the block partition: nblocks equal-ish blocks of size 64
    let nblocks = (n / 64).max(1);
    let (bsmall, nlarge) = (n / nblocks, n % nblocks);
    let blarge = bsmall + 1;
    let nsmall = nblocks - nlarge;
    let mut start_stop_pairs: Vec<(usize, usize)> = Vec::with_capacity(nblocks);
    let mut start = 0;
    for (count, size) in [(nsmall, bsmall), (nlarge, blarge)] {
        for _ in 0..count {
            start_stop_pairs.push((start, start + size));
            start += size;
        }
    }

    // within-block interactions (the Cython within_block_loop, in Rust)
    for &(blk_start, blk_stop) in &start_stop_pairs {
        for j in blk_start..blk_stop {
            for i in (blk_start..j).rev() {
                let mut s = zero;
                for k in (i + 1)..j {
                    s = s + *at(&r, n, i, k) * *at(&r, n, k, j);
                }
                let denom = *at(&r, n, i, i) + *at(&r, n, j, j);
                let num = *at(t, ld, i, j) - s;
                if denom != zero {
                    *at_mut(&mut r, n, i, j) = num / denom;
                } else if num == zero {
                    *at_mut(&mut r, n, i, j) = zero;
                } else {
                    return rstsr_invalid!(
                        "sqrtm: failed to find the matrix square root (a singular triangular block)"
                    );
                }
            }
        }
    }

    // between-block interactions through ?TRSYL
    for j in 0..nblocks {
        let (jstart, jstop) = start_stop_pairs[j];
        for i in (0..j).rev() {
            let (istart, istop) = start_stop_pairs[i];
            let (mi, mj) = (istop - istart, jstop - jstart);
            // S = T[istart:istop, jstart:jstop], minus R[i, mid] @ R[mid, j]
            let mut s: Vec<T> = (0..mi * mj).map(|k| *at(t, ld, istart + (k % mi), jstart + (k / mi))).collect();
            if j - i > 1 {
                let mid = (istop, jstart);
                let r_mid_left: Vec<T> =
                    (0..mi * (mid.1 - mid.0)).map(|k| *at(&r, n, istart + (k % mi), mid.0 + (k / mi))).collect();
                let r_mid_right: Vec<T> = (0..(mid.1 - mid.0) * mj)
                    .map(|k| *at(&r, n, mid.0 + (k % (mid.1 - mid.0)), jstart + (k / (mid.1 - mid.0))))
                    .collect();
                let product = matmul_tight(&r_mid_left, mi, mid.1 - mid.0, &r_mid_right, mj, device)?;
                for (k, p) in product.into_iter().enumerate() {
                    s[k] = s[k] - p;
                }
            }
            // R_ii X + X R_jj = S
            let r_ii: Vec<T> = (0..mi * mi).map(|k| *at(&r, n, istart + (k % mi), istart + (k / mi))).collect();
            let r_jj: Vec<T> = (0..mj * mj).map(|k| *at(&r, n, jstart + (k % mj), jstart + (k / mj))).collect();
            let (x, scale, _info) = trsyl_block(&r_ii, mi, &r_jj, mj, &s, device)?;
            for (k, xk) in x.iter().enumerate() {
                *at_mut(&mut r, n, istart + (k % mi), jstart + (k / mi)) = *xk * scale;
            }
        }
    }
    Ok(r)
}
