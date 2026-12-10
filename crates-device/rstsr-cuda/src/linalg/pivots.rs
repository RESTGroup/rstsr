//! The pivot kit: the device twins of the CPU's host pivot work. The CPU
//! converts `?getrf` pivots to 0-based on the host (`ipiv -= 1;`), turns them
//! into a permutation (`lu_ipiv_to_perm`), swaps rows of a right-hand side
//! (`lu_swap_rows`) and sums a factor's diagonal for `slogdet`. Each of those
//! is one launch here; nothing is read back.
//!
//! The pivot buffer keeps the called library's width (`int` for the legacy
//! calls, `long long` for the 64-bit ones) and a public permutation is
//! `usize`, as on the CPU.

use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernels::pivots as k;
use crate::prelude_dev::*;

/// A library pivot index width: `int` for the legacy cuSOLVER calls,
/// `long long` for the 64-bit (`X`) ones.
pub(crate) trait PivotWidth: CudaDType {}
impl PivotWidth for i32 {}
impl PivotWidth for i64 {}
impl PivotWidth for usize {}

/// `ipiv -= 1` in place (the CPU builder's `ipiv -= 1;`).
pub(crate) fn ipiv_to_zero_based<P: PivotWidth>(
    device: &DeviceCuda,
    ipiv: TensorViewMut<'_, P, DeviceCuda, Ix1>,
) -> Result<()> {
    k::shift(device, ipiv, -1)
}

/// `ipiv += 1` in place (the CPU builder's `ipiv += 1;`, the `getri` input).
pub(crate) fn ipiv_to_one_based<P: PivotWidth>(
    device: &DeviceCuda,
    ipiv: TensorViewMut<'_, P, DeviceCuda, Ix1>,
) -> Result<()> {
    k::shift(device, ipiv, 1)
}

/// The permutation of an LU factor: the CPU's `lu_ipiv_to_perm(ipiv, m)`,
/// with `ipiv` already 0-based.
pub(crate) fn lu_permutation<P: PivotWidth>(
    device: &DeviceCuda,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    m: usize,
    perm: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
) -> Result<()> {
    k::to_perm(device, ipiv, m, perm)
}

/// The inverse of [`lu_permutation`]: the CPU's `lu_perm_to_ipiv(p)`.
pub(crate) fn perm_to_ipiv(
    device: &DeviceCuda,
    perm: TensorView<'_, usize, DeviceCuda, Ix1>,
    ipiv: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
) -> Result<()> {
    k::perm_to_ipiv(device, perm, ipiv)
}

/// The unit-lower factor of one slice from its LU factor, optionally
/// row-gathered by a permutation (`P L`).
pub(crate) fn lu_pl_into<T: CudaDType>(
    device: &DeviceCuda,
    src: TensorView<'_, T, DeviceCuda, Ix2>,
    perm: Option<TensorView<'_, usize, DeviceCuda, Ix1>>,
    dst: TensorViewMut<'_, T, DeviceCuda, Ix2>,
) -> Result<()> {
    k::lu_pl_into(device, src, perm, dst)
}

/// The `?getrs` row swaps of a right-hand side: the CPU's
/// `lu_swap_rows(b, ipiv, forward)`.
pub(crate) fn permute_rows<P: PivotWidth, T: CudaDType>(
    device: &DeviceCuda,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    b: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    forward: bool,
) -> Result<()> {
    k::apply_row_perm(device, ipiv, b, forward)
}

/// [`crate::kernels::pivots::slogdet_from_factors`] through the kit.
///
/// # Safety
/// The output pointers must be live device scalars of the given types.
pub(crate) unsafe fn slogdet_from_factors<P: PivotWidth, T>(
    device: &DeviceCuda,
    lu: TensorView<'_, T, DeviceCuda, Ix2>,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    sign: Option<*mut T>,
    logabs: Option<*mut T::Real>,
    det: Option<*mut T>,
) -> Result<()>
where
    T: CudaBlasFloat,
    T::Real: CudaDType,
{
    unsafe { k::slogdet_from_factors(device, lu, ipiv, sign, logabs, det) }
}

/// The CPU's `ldl_sanitize_ipiv` plus the block-diagonal split of
/// `ref_impl_ldl_into_f`, as four launches: the compact `?sytrf` / `?hetrf`
/// factor `ldu` and its signed `ipiv` expanded into the pre-zeroed `lu`, `d`
/// and `perm` (with `A = lu d lu^H`, or `lu^T` for the symmetric form, and
/// `lu[perm, :]` triangular). The pivot work runs on the device: nothing is
/// read back, and the malformed-pivot error the CPU raises is clamped here
/// (a kernel cannot raise; a successful factorization never produces one).
pub(crate) fn ldl_split<T, P>(
    device: &DeviceCuda,
    ldu: TensorView<'_, T, DeviceCuda, Ix2>,
    ipiv: TensorView<'_, P, DeviceCuda, Ix1>,
    mut lu: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    mut d: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    mut perm: TensorViewMut<'_, usize, DeviceCuda, Ix1>,
    lower: bool,
    hermitian: bool,
) -> Result<()>
where
    T: CudaBlasFloat,
    P: PivotWidth,
{
    let n = ldu.shape()[0];
    rstsr_assert!(
        lu.shape() == ldu.shape() && d.shape() == ldu.shape(),
        InvalidLayout,
        "ldl: the factors and `ldu` differ in shape"
    )?;
    rstsr_assert!(
        ipiv.shape()[0] == n && perm.shape()[0] == n,
        InvalidLayout,
        "ldl: a pivot array of the wrong length"
    )?;
    if n == 0 {
        return Ok(());
    }
    let swap = crate::buffer::CudaBuffer::<usize>::new_f(device.stream(), n)?;
    let pivots = crate::buffer::CudaBuffer::<i32>::new_f(device.stream(), n)?;
    k::ldl_sanitize(device, ipiv, &swap, &pivots, perm.view_mut(), lower)?;
    k::ldl_split(device, ldu, &pivots, lu.view_mut(), d.view_mut(), lower, hermitian)?;
    k::ldl_interchange(device, &swap, &pivots, lu.view_mut(), lower)?;
    k::ldl_perm_invert(device, perm, &swap, n)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::lapack_solve::sytrf::DSYTRF;
    use num::complex::Complex64 as c64;
    use num::Complex;
    use rstsr::prelude::*;
    use rstsr_linalg_traits::ref_impl_blas::{lu_ipiv_to_perm, lu_perm_to_ipiv};

    /// The transpose of an `n x n` row-major host matrix.
    fn transpose(a: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = a[j * n + i];
            }
        }
        out
    }

    /// `n x n` row-major product of two host matrices.
    fn mm(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
            }
        }
        out
    }

    /// The `n x n` `(lu, d, perm)` outputs of one split, pre-zeroed as the
    /// CPU's `ref_impl_ldl_into_f` expects.
    fn split_f64(
        device: &DeviceCuda,
        ldu: TensorView<'_, f64, DeviceCuda, Ix2>,
        ipiv: TensorView<'_, i32, DeviceCuda, Ix1>,
        lower: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
        let n = ldu.shape()[0];
        let mut lu = TensorMutable::Owned(rt::asarray((vec![0.0f64; n * n], [n, n].c(), device)).into_dim::<Ix2>());
        let mut d = TensorMutable::Owned(rt::asarray((vec![0.0f64; n * n], [n, n].c(), device)).into_dim::<Ix2>());
        let mut perm = TensorMutable::Owned(rt::asarray((vec![0usize; n], [n].c(), device)).into_dim::<Ix1>());
        ldl_split(device, ldu, ipiv, lu.view_mut(), d.view_mut(), perm.view_mut(), lower, true).rstsr_unwrap();
        let lu_h = crate::transfer::d2h_full(lu.view().raw()).rstsr_unwrap();
        let d_h = crate::transfer::d2h_full(d.view().raw()).rstsr_unwrap();
        let perm_h = crate::transfer::d2h_full(perm.view().raw()).rstsr_unwrap();
        (lu_h, d_h, perm_h)
    }

    /// The device split expands the compact factor as the CPU's
    /// `ref_impl_ldl_into_f` does: exactly for a 1x1-only case, by
    /// reconstruction `A = lu d lu^T` (with `lu[perm, :]` unit triangular) for
    /// a factor carrying a 2x2 block, and with the conjugate mirror of a
    /// Hermitian 2x2 block.
    #[test]
    fn the_ldl_split_matches_the_cpu_factor_expansion() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);

        // [[2, 1], [1, 3]]: one 1x1 block, no interchange
        let a = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let (ldu, ipiv) = DSYTRF::default().a(a.view()).uplo(Lower).build().rstsr_unwrap().run().rstsr_unwrap();
        let (lu, d, perm) = split_f64(&device, ldu.view(), ipiv.view(), true);
        assert_eq!(perm, [0, 1]);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-14;
        assert!(near(lu[0], 1.0) && near(lu[1], 0.0), "{lu:?}");
        assert!(near(lu[2], 0.5) && near(lu[3], 1.0), "{lu:?}");
        assert!(near(d[0], 2.0) && near(d[1], 0.0), "{d:?}");
        assert!(near(d[2], 0.0) && near(d[3], 2.5), "{d:?}");

        // a symmetric matrix whose first pivot is 2x2 (zero diagonal)
        let a_vals = vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 3.0];
        let a = rt::asarray((a_vals.clone(), [4, 4].c(), &device)).into_dim::<Ix2>();
        let (ldu, ipiv) = DSYTRF::default().a(a.view()).uplo(Lower).build().rstsr_unwrap().run().rstsr_unwrap();
        let (lu, d, perm) = split_f64(&device, ldu.view(), ipiv.view(), true);
        // `lu[perm, :]` is unit lower triangular
        for i in 0..4 {
            for j in 0..4 {
                let v = lu[perm[i] * 4 + j];
                if j > i {
                    assert!(near(v, 0.0), "row {i}, column {j}: {v}");
                } else if j == i {
                    assert!(near(v, 1.0), "row {i}, column {j}: {v}");
                }
            }
        }
        // A = lu d lu^T
        let lud = mm(&lu, &d, 4);
        let recon = mm(&lud, &transpose(&lu, 4), 4);
        for (k, (&got, &want)) in recon.iter().zip(a_vals.iter()).enumerate() {
            assert!(near(got, want), "entry {k}: {got} against {want}");
        }

        // a 1x1 pivot that interchanges rows: `Bunch-Kaufman` swaps row 1 up
        // (`|a11| * |a22| >= alpha * a21^2`), so the permutation is not the
        // identity and the transposition order matters
        let a_vals = vec![1.0, 2.0, 0.0, 2.0, 4.0, 1.0, 0.0, 1.0, 3.0];
        let a = rt::asarray((a_vals.clone(), [3, 3].c(), &device)).into_dim::<Ix2>();
        let (ldu, ipiv) = DSYTRF::default().a(a.view()).uplo(Lower).build().rstsr_unwrap().run().rstsr_unwrap();
        let (lu, d, perm) = split_f64(&device, ldu.view(), ipiv.view(), true);
        assert_ne!(perm, [0, 1, 2], "the fixture must interchange");
        for i in 0..3 {
            for j in 0..3 {
                let v = lu[perm[i] * 3 + j];
                if j > i {
                    assert!(near(v, 0.0), "interchange, row {i}, column {j}: {v}");
                } else if j == i {
                    assert!(near(v, 1.0), "interchange, row {i}, column {j}: {v}");
                }
            }
        }
        let lud = mm(&lu, &d, 3);
        let recon = mm(&lud, &transpose(&lu, 3), 3);
        for (k, (&got, &want)) in recon.iter().zip(a_vals.iter()).enumerate() {
            assert!(near(got, want), "interchange, entry {k}: {got} against {want}");
        }

        // a hand-built Hermitian 2x2 block: the mirror entry is conjugated
        let v = Complex::new(1.0, -1.0);
        let ldu = rt::asarray((
            vec![Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), v, Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &device,
        ))
        .into_dim::<Ix2>();
        let ipiv = rt::asarray((vec![-2i32, -2], [2].c(), &device)).into_dim::<Ix1>();
        let n = 2;
        let mut d =
            TensorMutable::Owned(rt::asarray((vec![Complex::new(0.0, 0.0); 4], [2, 2].c(), &device)).into_dim::<Ix2>());
        let mut lu =
            TensorMutable::Owned(rt::asarray((vec![Complex::new(0.0, 0.0); 4], [n, n].c(), &device)).into_dim::<Ix2>());
        let mut perm = TensorMutable::Owned(rt::asarray((vec![0usize; n], [n].c(), &device)).into_dim::<Ix1>());
        ldl_split(&device, ldu.view(), ipiv.view(), lu.view_mut(), d.view_mut(), perm.view_mut(), true, true)
            .rstsr_unwrap();
        let d_h: Vec<Complex<f64>> = crate::transfer::d2h_full(d.view().raw()).rstsr_unwrap();
        let lu_h: Vec<Complex<f64>> = crate::transfer::d2h_full(lu.view().raw()).rstsr_unwrap();
        assert_eq!(d_h[2], v);
        assert_eq!(d_h[1], v.conj());
        assert_eq!(d_h[0], Complex::new(0.0, 0.0));
        assert_eq!(lu_h, vec![
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 0.0)
        ]);
    }

    /// The four kernels agree with the CPU helpers: the 0-based conversion,
    /// the LU permutation, the row swaps (both directions, both orders) and
    /// `slogdet`'s factor sum.
    #[test]
    fn the_kit_matches_the_cpu_pivot_helpers() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);

        // the library's 1-based pivots -> the CPU's 0-based sequence
        let ipiv = rt::asarray((vec![2i32, 2, 3], [3].c(), &device)).into_dim::<Ix1>();
        let mut ipiv = TensorMutable::Owned(ipiv);
        ipiv_to_zero_based(&device, ipiv.view_mut()).rstsr_unwrap();
        let zero_based: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(zero_based, [1, 1, 2]);

        // the permutation of a 4 x 4 LU factor
        let perm = rt::asarray((vec![0usize; 4], [4].c(), &device)).into_dim::<Ix1>();
        let mut perm = TensorMutable::Owned(perm);
        lu_permutation(&device, ipiv.view(), 4, perm.view_mut()).rstsr_unwrap();
        let host_perm: Vec<usize> = crate::transfer::d2h_full(perm.view().raw()).rstsr_unwrap();
        assert_eq!(host_perm, lu_ipiv_to_perm(&[1, 1, 2], 4));

        // the row swaps of a 4 x 2 right-hand side: forward and backward,
        // row-major and column-major storage
        let cols: Vec<f64> = (0..8).map(|k| k as f64).collect();
        let pivots = [1usize, 1, 2];
        for (c_order, forward) in [(true, true), (true, false), (false, true), (false, false)] {
            let desc = if c_order { [4usize, 2].c() } else { [4usize, 2].f() };
            let b = rt::asarray((cols.clone(), desc, &device)).into_dim::<Ix2>();
            let mut b = TensorMutable::Owned(b);
            permute_rows(&device, ipiv.view(), b.view_mut(), forward).rstsr_unwrap();
            let got: Vec<f64> = crate::transfer::d2h_full(b.view().raw()).rstsr_unwrap();
            // the CPU's `lu_swap_rows` on the same storage layout
            let (s0, s1) = if c_order { (2, 1) } else { (1, 4) };
            let mut want = cols.clone();
            for k in 0..pivots.len() {
                let i = if forward { k } else { pivots.len() - 1 - k };
                let p = pivots[i];
                for j in 0..2 {
                    want.swap(i * s0 + j * s1, p * s0 + j * s1);
                }
            }
            assert_eq!(got, want, "c_order = {c_order}, forward = {forward}");
        }

        // slogdet of one factor: diagonal (-2, 3, 0.5) with one pivot flip
        let vals = vec![-2.0, 7.0, 9.0, 0.0, 3.0, 8.0, 0.0, 0.0, 0.5];
        let lu = rt::asarray((vals, [3usize, 3].c(), &device)).into_dim::<Ix2>();
        let piv = rt::asarray((vec![0i32, 2, 2], [3].c(), &device)).into_dim::<Ix1>();
        let mut sign = TensorMutable::Owned(rt::asarray((vec![0.0f64], [1].c(), &device)).into_dim::<Ix1>());
        let mut logabs = TensorMutable::Owned(rt::asarray((vec![0.0f64], [1].c(), &device)).into_dim::<Ix1>());
        let mut det = TensorMutable::Owned(rt::asarray((vec![0.0f64], [1].c(), &device)).into_dim::<Ix1>());
        let (ps, pl, pd) = (sign.view_mut().as_mut_ptr(), logabs.view_mut().as_mut_ptr(), det.view_mut().as_mut_ptr());
        // SAFETY: three live device scalars
        unsafe { slogdet_from_factors(&device, lu.view(), piv.view(), Some(ps), Some(pl), Some(pd)) }.rstsr_unwrap();
        let read = |t: &TensorMutable<'_, f64, DeviceCuda, Ix1>| -> f64 {
            crate::transfer::d2h_full(t.view().raw()).rstsr_unwrap()[0]
        };
        assert_eq!(read(&sign), 1.0);
        assert!((read(&logabs) - 3.0f64.ln()).abs() < 1e-12);
        assert!((read(&det) - 3.0).abs() < 1e-12);

        // the complex sign path: diagonal (1 + 1i, 2), no pivot flip
        let one_i = c64::new(1.0, 1.0);
        let vals = vec![one_i, c64::new(5.0, 0.0), c64::new(0.0, 0.0), c64::new(2.0, 0.0)];
        let lu = rt::asarray((vals, [2usize, 2].c(), &device)).into_dim::<Ix2>();
        let piv = rt::asarray((vec![0i32, 1], [2].c(), &device)).into_dim::<Ix1>();
        let mut zsign =
            TensorMutable::Owned(rt::asarray((vec![c64::new(0.0, 0.0)], [1].c(), &device)).into_dim::<Ix1>());
        let mut zdet =
            TensorMutable::Owned(rt::asarray((vec![c64::new(0.0, 0.0)], [1].c(), &device)).into_dim::<Ix1>());
        let mut zlog = TensorMutable::Owned(rt::asarray((vec![0.0f64], [1].c(), &device)).into_dim::<Ix1>());
        let (pz, pl, pd) = (zsign.view_mut().as_mut_ptr(), zlog.view_mut().as_mut_ptr(), zdet.view_mut().as_mut_ptr());
        // SAFETY: three live device scalars
        unsafe { slogdet_from_factors(&device, lu.view(), piv.view(), Some(pz), Some(pl), Some(pd)) }.rstsr_unwrap();
        let zsign: Vec<c64> = crate::transfer::d2h_full(zsign.view().raw()).rstsr_unwrap();
        let zdet: Vec<c64> = crate::transfer::d2h_full(zdet.view().raw()).rstsr_unwrap();
        let zlog: Vec<f64> = crate::transfer::d2h_full(zlog.view().raw()).rstsr_unwrap();
        let s2 = 0.5f64.sqrt();
        assert!((zsign[0] - c64::new(s2, s2)).norm() < 1e-12);
        assert!((zdet[0] - c64::new(2.0, 2.0)).norm() < 1e-12);
        assert!((zlog[0] - (2.0 * 2.0f64.sqrt()).ln()).abs() < 1e-12);
    }

    /// The remaining kit helpers agree with the CPU on both pivot widths: the
    /// one-based shift, `perm_to_ipiv`, `lu_pl_into`, and `slogdet` with the
    /// 64-bit pivots the generic entries return.
    #[test]
    fn the_kit_helpers_match_the_cpu_on_i32_and_i64() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);

        // i32 one-based shift and permutation
        let ipiv = rt::asarray((vec![1i32, 1, 2], [3].c(), &device)).into_dim::<Ix1>();
        let mut ipiv = TensorMutable::Owned(ipiv);
        ipiv_to_one_based(&device, ipiv.view_mut()).rstsr_unwrap();
        let one_based: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(one_based, [2, 2, 3]);

        // the 64-bit width is the generic entries' and must agree with i32
        let ipiv64 = rt::asarray((vec![2i64, 2, 3], [3].c(), &device)).into_dim::<Ix1>();
        let mut ipiv64 = TensorMutable::Owned(ipiv64);
        ipiv_to_zero_based(&device, ipiv64.view_mut()).rstsr_unwrap();
        let zero_based: Vec<i64> = crate::transfer::d2h_full(ipiv64.view().raw()).rstsr_unwrap();
        assert_eq!(zero_based, [1, 1, 2]);
        let mut perm = TensorMutable::Owned(rt::zeros_f(([4usize], &device)).rstsr_unwrap().into_dim::<Ix1>());
        lu_permutation(&device, ipiv64.view(), 4, perm.view_mut()).rstsr_unwrap();
        let host_perm: Vec<usize> = crate::transfer::d2h_full(perm.view().raw()).rstsr_unwrap();
        assert_eq!(host_perm, lu_ipiv_to_perm(&[1, 1, 2], 4));

        // the inverse conversion
        let p = [2usize, 0, 1];
        let perm = rt::asarray((p.to_vec(), [3].c(), &device)).into_dim::<Ix1>();
        let mut ipiv = TensorMutable::Owned(rt::zeros_f(([3usize], &device)).rstsr_unwrap().into_dim::<Ix1>());
        perm_to_ipiv(&device, perm.view(), ipiv.view_mut()).rstsr_unwrap();
        let got: Vec<usize> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(got, lu_perm_to_ipiv(&p));

        // the unit-lower factor, gathered by the permutation
        let src =
            rt::asarray((vec![1.0f64, 9.0, 9.0, 2.0, 1.0, 9.0, 3.0, 4.0, 1.0], [3, 3].c(), &device)).into_dim::<Ix2>();
        let perm = rt::asarray((vec![2usize, 0, 1], [3].c(), &device)).into_dim::<Ix1>();
        let mut dst = TensorMutable::Owned(rt::zeros_f(([3usize, 3], &device)).rstsr_unwrap().into_dim::<Ix2>());
        lu_pl_into(&device, src.view(), Some(perm.view()), dst.view_mut()).rstsr_unwrap();
        let got: Vec<f64> = crate::transfer::d2h_full(dst.view().raw()).rstsr_unwrap();
        assert_eq!(got, vec![3.0, 4.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0]);

        // slogdet with the 64-bit pivots
        let lu = rt::asarray((vec![2.0f64, 0.0, 0.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let piv = rt::asarray((vec![0i64, 1], [2].c(), &device)).into_dim::<Ix1>();
        let mut sign = TensorMutable::Owned(rt::asarray((vec![0.0f64], [1].c(), &device)).into_dim::<Ix1>());
        let mut logabs = TensorMutable::Owned(rt::asarray((vec![0.0f64], [1].c(), &device)).into_dim::<Ix1>());
        let (ps, pl) = (sign.view_mut().as_mut_ptr(), logabs.view_mut().as_mut_ptr());
        // SAFETY: two live device scalars
        unsafe { slogdet_from_factors(&device, lu.view(), piv.view(), Some(ps), Some(pl), None) }.rstsr_unwrap();
        let sign: Vec<f64> = crate::transfer::d2h_full(sign.view().raw()).rstsr_unwrap();
        let logabs: Vec<f64> = crate::transfer::d2h_full(logabs.view().raw()).rstsr_unwrap();
        assert!((sign[0] - 1.0).abs() < 1e-12);
        assert!((logabs[0] - 6.0f64.ln()).abs() < 1e-12);
    }
}
