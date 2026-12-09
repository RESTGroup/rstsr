//! The CUDA `sysv` translation: the twin of `driver_impl/lapack/solve/sysv.rs`
//! (ADR-0009). The CPU calls one routine, `?sysv`; cuSOLVER has no such
//! combined entry, so the device composes the two halves the generic API
//! splits — the typed `?sytrf` factorization ([`crate::driver_impl::cusolver
//! ::solve::sytrf::sytrf_factor`], i32 pivots, the call's own `info`) and the
//! generic `cusolverDnXsytrs` solve ([`sytrs_solve`], i64 pivots, argument-only
//! `info`) — under the CPU thunk's layout branch: a row-major pair is relaid
//! out into tight column-major scratches once, both calls run on them, and
//! both operands are written back on a non-failing `info`.
//!
//! The substitutions the device forces: the pivots are widened to i64 with
//! `astype` between the two calls (the generic solve's contract; the CPU's
//! `?sysv` keeps them i32 and hands them back); the solve's `info` cannot
//! share the factorization's slot (a singular factor is the factorization's
//! positive `info`, the solve's is `-i` only), so it gets its own slot,
//! reported on `b`; and `nrhs == 0` skips the solve altogether instead of
//! passing a dummy `B` that `?sysv` would ignore.
//!
//! The Hermitian complex form is refused, as in the `sytrf` translation: the
//! legacy complex factor is the symmetric one (see that file's doc).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::solve::sytrf::{sytrf_factor, CusolverSytrfScalar};
use crate::driver_impl::cusolver::solve::xsytrs::sytrs_solve;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::linalg::lapack_solve::sysv::CusolverSysvDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;

/// The CPU thunk's layout branch and both statements on the packed operands.
impl<T, const HERMI: bool> CusolverSysvDriverAPI<T, HERMI> for DeviceCuda
where
    T: CudaBlasFloat + CusolverSytrfScalar + CusolverScalar,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_sysv(
        device: &DeviceCuda,
        order: FlagOrder,
        uplo: FlagUpLo,
        n: usize,
        nrhs: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        info: &InfoSlot,
    ) -> Result<()> {
        // the Hermitian complex form: the legacy `?sytrf` is the symmetric one
        rstsr_assert!(
            !(HERMI && T::IS_COMPLEX),
            UnImplemented,
            "cusolver: the Hermitian (complex) factorization is not available: the legacy `?sytrf` is \
             the complex-symmetric one and `cusolverDnXhetrf` needs CUDA 13.4"
        )?;
        // Check leading dimension(s): the CPU thunk's `-5`/`-8` are host checks
        if order == RowMajor {
            rstsr_assert!(lda >= n, InvalidLayout, "Lapack SYSV: illegal leading dimension of A (Fortran argument 5)")?;
        }
        // Allocate memory for temporary array(s) and transpose input matrices
        // SAFETY: `a` is a live operand block
        let mut packed_a = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
        // Call LAPACK function and adjust info: the factorization's `info` is
        // the call's (a positive value is a singular `D`, and fails the outputs)
        // SAFETY: `packed_a` is the operand as the routine sees it
        unsafe { sytrf_factor(device, uplo, n, packed_a.ptr(), packed_a.ld(), ipiv.as_mut_ptr(), info)? };
        if nrhs > 0 {
            // SAFETY: `b` is a live operand block
            let mut packed_b = unsafe { pack_r2c(device, order, b.view_mut(), "B")? };
            // the generic solve's contract: the 64-bit pivots
            let ipiv64 = ipiv.view().astype::<i64>().into_owned();
            // the solve's `info` is argument-only, so it has its own slot
            let solve_info = InfoSlot::new_f(device.stream(), "Lapack SYSV", InfoRule::AnyNonzero)?;
            // SAFETY: both packed operands are the factors and the right-hand side
            unsafe {
                sytrs_solve(
                    device,
                    uplo,
                    n,
                    nrhs,
                    packed_a.ptr(),
                    packed_a.ld(),
                    ipiv64.as_ptr(),
                    packed_b.ptr(),
                    packed_b.ld(),
                    &solve_info,
                )?;
            }
            // Transpose output matrix (the CPU thunk: only on `info == 0`)
            // SAFETY: `packed_b` borrows `b`, which is unchanged in layout
            unsafe { unpack_c2r(device, order, &packed_b, b.view_mut(), "B", info)? };
            solve_info.report(device, b.view())?;
        }
        // Transpose output matrix (the CPU thunk: only on `info == 0`)
        // SAFETY: `packed_a` borrows `a`, which is unchanged in layout
        unsafe { unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::lapack_solve::sysv::{ZHESV, ZSYSV};
    use num::Complex;
    use rstsr::prelude::*;

    /// Solve one 2 x 2 complex system through the composed driver, returning
    /// the row-major solution.
    fn solve(symmetric: bool) -> Result<Vec<Complex<f64>>> {
        let device = DeviceCuda::new(0);
        let (a01, a10) = match symmetric {
            // the symmetric A: A^T = A
            true => (Complex::new(1.0, 1.0), Complex::new(1.0, 1.0)),
            // the Hermitian A: A^H = A
            false => (Complex::new(1.0, 1.0), Complex::new(1.0, -1.0)),
        };
        let a = rt::asarray((vec![Complex::new(2.0, 0.0), a01, a10, Complex::new(3.0, 0.0)], [2, 2].c(), &device))
            .into_dim::<Ix2>();
        let b =
            rt::asarray((vec![Complex::new(1.0, 0.0), Complex::new(0.0, 0.0)], [2, 1].c(), &device)).into_dim::<Ix2>();
        let x = match symmetric {
            true => ZSYSV::default().a(a.view()).b(b.view()).uplo(Lower).build()?.run()?.2,
            // the Hermitian form's refusal is the case under test
            false => ZHESV::default().a(a.view()).b(b.view()).uplo(Lower).build()?.run()?.2,
        };
        let view = x.view();
        let contig = view.to_contig(RowMajor);
        DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(contig.storage())
    }

    /// The complex `?sytrf` is the symmetric factorization: the symmetric
    /// `A x = b` is solved exactly, and the Hermitian form is refused instead
    /// of answered with the transpose system's solution.
    #[test]
    fn the_complex_factorization_is_the_symmetric_one() {
        if !crate::registry::is_available() {
            return;
        }
        // A = [[2, 1+i], [1+i, 3]], b = (1, 0): det = 6 - 2i
        let x = solve(true).rstsr_unwrap();
        assert!((x[0] - Complex::new(0.45, 0.15)).norm() < 1e-12, "{x:?}");
        assert!((x[1] - Complex::new(-0.1, -0.2)).norm() < 1e-12, "{x:?}");
        // the Hermitian form: refused, not the 0.45 - 0.15i the transpose
        // system would give
        let err = solve(false).expect_err("the Hermitian complex form must be refused");
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    }
}
