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

/// `ipiv -= 1` in place (the CPU builder's `ipiv -= 1;`).
pub(crate) fn ipiv_to_zero_based<P: PivotWidth>(
    device: &DeviceCuda,
    ipiv: TensorViewMut<'_, P, DeviceCuda, Ix1>,
) -> Result<()> {
    k::zero_based(device, ipiv)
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

#[cfg(test)]
mod tests {
    use super::*;
    use num::complex::Complex64 as c64;
    use rstsr::prelude::*;
    use rstsr_linalg_traits::ref_impl_blas::lu_ipiv_to_perm;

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
}
