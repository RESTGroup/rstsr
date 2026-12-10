//! The CUDA `gesv` translation: the twin of `driver_impl/lapack/solve/gesv.rs`
//! (ADR-0009) — the `_work` tier with the layout branch (`gesv_work`) and the
//! driver tier as a forward, as the CPU's is (neither has a workspace of its
//! own).
//!
//! cuSOLVER has no `?gesv`, so the CPU's one LAPACK call is two here: the
//! generic `cusolverDnXgetrf` factorization and the `cusolverDnXgetrs` solve on
//! the same factors (`xgetrf.rs`, `xgetrs.rs`), run on one tight column-major
//! scratch for a row-major pair. The factorization's `info` is the caller's
//! slot — a positive value is a singular `U` and fails both outputs, as `?gesv`
//! does — and the solve's argument-only `info` gets its own slot. The pivots
//! are the generic API's `i64`; the builder narrows them to the CPU's `i32`.
//!
//! The file name is the CPU routine: `gesv` is a composition rather than one
//! generic entry, so it carries no `x` prefix.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::solve::xgetrf::xgetrf_factor;
use crate::driver_impl::cusolver::solve::xgetrs::getrs_solve;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::linalg::lapack_solve::gesv::CusolverGesvDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;

/// The LAPACKE `_work` tier of `gesv`: the layout branch of the CPU thunk.
/// Column-major: the caller's buffers through the given leading dimensions.
/// Row-major: an illegal leading dimension is the `-4`/`-7` of Fortran argument
/// numbering, a host check here; the pair is relaid out into tight
/// column-major scratches (`ld_t = n.max(1)`), both calls run on them, and both
/// operands are written back on a non-failing `info`. `nrhs == 0` touches
/// neither `B` nor its leading dimension (the CPU thunk's scratch exists for
/// the library's argument slice; the device's call does not take one).
///
/// # Safety
/// `a` and `b` live `[n, n]` and `[n, nrhs]` operands on the device; `pivots`
/// has `n` entries; `info` the caller's slot; all on the device's stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gesv_work<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    n: usize,
    nrhs: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    pivots: *mut i64,
    b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    ldb: usize,
    info: &InfoSlot,
) -> Result<()> {
    // the solve's `info` is argument-only, so it has its own slot
    let solve_info = InfoSlot::new_f(device.stream(), "Lapack GESV", InfoRule::AnyNonzero)?;
    // the CPU thunk checks both leading dimensions before anything runs; B's
    // minimum is LAPACK's `n` (the bridge's `nrhs` on the row-major arm)
    rstsr_assert!(lda >= n, InvalidLayout, "Lapack GESV: illegal leading dimension of A (Fortran argument 4)")?;
    let ldb_min = match order {
        RowMajor => nrhs,
        ColMajor => n,
    };
    rstsr_assert!(ldb >= ldb_min, InvalidLayout, "Lapack GESV: illegal leading dimension of B (Fortran argument 7)")?;
    match order {
        ColMajor => {
            // Call LAPACK function and adjust info (the factorization's slot)
            // SAFETY: `a` is a live operand block
            unsafe { xgetrf_factor(device, n, n, a.view_mut().as_mut_ptr(), lda, pivots, info)? };
            if nrhs > 0 {
                // SAFETY: `a` holds the factors, `b` a live right-hand side
                unsafe {
                    getrs_solve(
                        device,
                        FlagTrans::N,
                        n,
                        nrhs,
                        a.view().as_ptr(),
                        lda,
                        pivots,
                        b.view_mut().as_mut_ptr(),
                        ldb,
                        &solve_info,
                    )?;
                }
                solve_info.report(device, b.view())?;
            }
            Ok(())
        },
        RowMajor => {
            // Allocate memory for temporary array(s) and transpose input matrices
            // SAFETY: `a` is a live operand block
            let mut packed_a = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
            // SAFETY: `packed_a` is the tight scratch of `a`
            unsafe { xgetrf_factor(device, n, n, packed_a.ptr(), packed_a.ld(), pivots, info)? };
            if nrhs > 0 {
                // SAFETY: `b` is a live operand block
                let mut packed_b = unsafe { pack_r2c(device, order, b.view_mut(), "B")? };
                // Call LAPACK function and adjust info
                // SAFETY: both packed operands are the factors and the right-hand side
                unsafe {
                    getrs_solve(
                        device,
                        FlagTrans::N,
                        n,
                        nrhs,
                        packed_a.ptr(),
                        packed_a.ld(),
                        pivots,
                        packed_b.ptr(),
                        packed_b.ld(),
                        &solve_info,
                    )?;
                }
                // Transpose the outputs in the CPU thunk's order: `A`, then `B`
                // SAFETY: `packed_a` borrows `a`, which is unchanged in layout
                unsafe { unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)? };
                // SAFETY: `packed_b` borrows `b`, which is unchanged in layout
                unsafe { unpack_c2r(device, order, &packed_b, b.view_mut(), "B", info)? };
                solve_info.report(device, b.view())?;
            } else {
                // no right-hand side: the factorization still writes back
                // SAFETY: `packed_a` borrows `a`, which is unchanged in layout
                unsafe { unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)? };
            }
            Ok(())
        },
    }
}

impl<T> CusolverGesvDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat + CusolverScalar,
{
    unsafe fn driver_gesv(
        device: &DeviceCuda,
        order: FlagOrder,
        n: usize,
        nrhs: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        ldb: usize,
        info: &InfoSlot,
    ) -> Result<()> {
        // the pivots are the generic API's `i64`; the seam keeps the CPU's `i32`
        // SAFETY: the caller's contract is this function's
        let mut pivots: Tensor<i64, DeviceCuda, Ix1> = unsafe { empty_f(([n], device))?.into_dim::<Ix1>() };
        // SAFETY: live operands; the tier runs the two calls
        unsafe { gesv_work(device, order, n, nrhs, a, lda, pivots.as_mut_ptr(), b, ldb, info)? };
        // the seam keeps the CPU's `i32`: convert, then write the caller's tensor
        let narrowed = pivots.view().astype::<i32>().into_owned();
        ipiv.assign_f(&narrowed)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::lapack_solve::gesv::DGESV;
    use num::Complex;
    use rstsr::prelude::*;

    /// The solve of a 2x2 system, row-major and column-major: the factors
    /// (`P A = L U`), the 0-based pivots and the solution `x = A^-1 b`.
    #[test]
    fn the_two_orders_solve_the_same_system() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        for desc in [[2usize, 2].c(), [2usize, 2].f()] {
            // A = [[4, 2], [2, 3]], b = [6, 7] row-major
            let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], desc, &device)).into_dim::<Ix2>();
            let b = rt::asarray((vec![6.0f64, 7.0], [2usize, 1].c(), &device)).into_dim::<Ix2>();
            let (a, ipiv, b) = DGESV::default().a(a.view()).b(b.view()).build().rstsr_unwrap().run().rstsr_unwrap();
            // the same matrix read row-major, whatever the storage order
            let host_a: Vec<f64> = crate::transfer::d2h_full(a.view().to_contig(RowMajor).raw()).rstsr_unwrap();
            let host_b: Vec<f64> = crate::transfer::d2h_full(b.view().to_contig(RowMajor).raw()).rstsr_unwrap();
            let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
            assert_eq!(pivots, [0, 1], "{host_a:?} {pivots:?}");
            // L = [[1, 0], [0.5, 1]], U = [[4, 2], [0, 2]]
            assert!((host_a[0] - 4.0).abs() < 1e-14, "{host_a:?}");
            assert!((host_a[1] - 2.0).abs() < 1e-14, "{host_a:?}");
            assert!((host_a[2] - 0.5).abs() < 1e-14, "{host_a:?}");
            assert!((host_a[3] - 2.0).abs() < 1e-14, "{host_a:?}");
            // x = A^-1 b = [0.5, 2]
            assert!((host_b[0] - 0.5).abs() < 1e-14, "{host_b:?}");
            assert!((host_b[1] - 2.0).abs() < 1e-14, "{host_b:?}");
        }
    }

    /// A complex right-hand side goes through the same generic pair: the
    /// operand type is `dataTypeA`/`dataTypeB`, the compute type its category.
    #[test]
    fn a_complex_system_is_solved_with_the_generic_pair() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // [[2 + i, 1], [1, 3]] x = [1, 0]
        let one_i = Complex::new(1.0, 0.0);
        let a = rt::asarray((
            vec![Complex::new(2.0, 1.0), Complex::new(1.0, 0.0), one_i, Complex::new(3.0, 0.0)],
            [2usize, 2].f(),
            &device,
        ))
        .into_dim::<Ix2>();
        let b = rt::asarray((vec![one_i, Complex::new(0.0, 0.0)], [2usize, 1].f(), &device)).into_dim::<Ix2>();
        let (a, ipiv, b) = crate::linalg::lapack_solve::gesv::ZGESV::default()
            .a(a.view())
            .b(b.view())
            .build()
            .rstsr_unwrap()
            .run()
            .rstsr_unwrap();
        let host_b: Vec<Complex<f64>> = crate::transfer::d2h_full(b.view().raw()).rstsr_unwrap();
        // x = A^-1 [1, 0]: the analytic solution of the 2x2 system
        let (a00, a01, a10, a11) =
            (Complex::new(2.0, 1.0), Complex::new(1.0, 0.0), Complex::new(1.0, 0.0), Complex::new(3.0, 0.0));
        let det = a00 * a11 - a01 * a10;
        let want0 = a11 / det;
        let want1 = -a10 / det;
        assert!((host_b[0] - want0).norm() < 1e-13, "{host_b:?} against {want0}");
        assert!((host_b[1] - want1).norm() < 1e-13, "{host_b:?} against {want1}");
        let host_a: Vec<Complex<f64>> = crate::transfer::d2h_full(a.view().raw()).rstsr_unwrap();
        assert!((host_a[0] - a00).norm() < 1e-13, "{host_a:?}");
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [0, 1]);
    }

    /// `nrhs == 0` factorizes and touches neither `B` nor its leading
    /// dimension (the CPU thunk's scratch is the library's argument slice; the
    /// device's solution call does not take one).
    #[test]
    fn zero_right_hand_sides_factor_only() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], [2usize, 2].f(), &device)).into_dim::<Ix2>();
        let b = rt::asarray((Vec::<f64>::new(), [2usize, 0].f(), &device)).into_dim::<Ix2>();
        let (a, ipiv, b) = DGESV::default().a(a.view()).b(b.view()).build().rstsr_unwrap().run().rstsr_unwrap();
        let host_a: Vec<f64> = crate::transfer::d2h_full(a.view().raw()).rstsr_unwrap();
        assert!((host_a[3] - 2.0).abs() < 1e-14, "{host_a:?}");
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots, [0, 1]);
        assert_eq!(b.view().shape(), &[2, 0]);
    }

    /// A right-hand side wider than `A`: `nrhs > n` is legal, and the
    /// column-major arm must check `ldb` against `n`, not against `nrhs`.
    #[test]
    fn a_wide_right_hand_side_solves_in_both_storage_orders() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // A = [[4, 2], [2, 3]], det = 8; B (row-major) = [[6, 1, 3], [7, 2, 4]]
        let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
        // the same B stored column-major: its leading dimension is `n = 2`
        let b = rt::asarray((vec![6.0f64, 7.0, 1.0, 2.0, 3.0, 4.0], [2usize, 3].f(), &device)).into_dim::<Ix2>();
        let (_, _, b) = DGESV::default().a(a.view()).b(b.view()).build().rstsr_unwrap().run().rstsr_unwrap();
        let host_b: Vec<f64> = crate::transfer::d2h_full(b.view().to_contig(RowMajor).raw()).rstsr_unwrap();
        let want = [0.5, -0.125, 0.125, 2.0, 0.75, 1.25];
        for (got, want) in host_b.iter().zip(want) {
            assert!((got - want).abs() < 1e-14, "{host_b:?}");
        }
    }
}
