//! The CUDA `getri` translation: the twin of `driver_impl/lapack/solve/getri.rs`
//! (ADR-0009) — the `_work` tier with the layout branch (`getri_work`) and the
//! driver tier as a forward, as the CPU's is apart from its workspace query.
//!
//! cuSOLVER has no `?getri`: the inverse is the generic `cusolverDnXgetrs`
//! solve of `A X = I` (`xgetrs.rs`) on the factors `?getrf` left, and the solve
//! takes no workspace — the CPU thunk's query and `lwork` have no counterpart.
//! The identity is a tight column-major scratch the solve overwrites, so the
//! solution is relayed from there into the caller's buffer: the CPU's `?getri`
//! inverts in place, this copies the solution back (`relayout2d`, the same
//! kernel the row-major bridge uses).
//!
//! The pivots are 1-based here (the builder's `ipiv += 1`) and the generic
//! solve takes `i64`; the driver tier widens the `i32` view with `astype`. A
//! singular `U` is not re-checked: `?getrs`' `info` is argument-only, so the
//! singularity is the factorization tier's to report.
//!
//! The file name is the CPU routine: `getri` is a composition rather than one
//! generic entry, so it carries no `x` prefix.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::solve::xgetrs::getrs_solve;
use crate::dtype::CudaBlasFloat;
use crate::kernels::transpose::relayout2d;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_solve::getri::CusolverGetriDriverAPI;
use crate::linalg::layout::pack_r2c;
use crate::prelude_dev::*;

/// The tight identity the solve overwrites, built on the device (the identity
/// is symmetric, so its row- and column-major readings agree).
fn identity<T: CudaBlasFloat>(device: &DeviceCuda, n: usize) -> Result<Tensor<T, DeviceCuda, Ix2>> {
    Ok(eye_f((n, device))?.into_dim::<Ix2>())
}

/// The LAPACKE `_work` tier of `getri`: the layout branch of the CPU thunk.
/// Column-major: the solve runs on the caller's factor and the solution is
/// relayed into its buffer through `lda`. Row-major: an illegal leading
/// dimension is the `-3` of Fortran argument numbering, a host check here; the
/// factor is relaid out into a tight column-major scratch, the solve runs on
/// it, and its solution is relayed into the caller's row-major buffer. The
/// write-back runs on a non-failing `info`, the CPU thunk's rule.
///
/// # Safety
/// `a` a live `[n, n]` operand on the device; `pivots` its `n` 1-based pivots;
/// `info` the caller's slot; all on the device's stream.
pub(crate) unsafe fn getri_work<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    order: FlagOrder,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    pivots: *const i64,
    info: &InfoSlot,
) -> Result<()> {
    // the solution of `A X = I` is the inverse; it lands in this scratch
    let mut b = identity(device, n)?;
    let gate = Some((info.buf(), info.rule()));
    match order {
        ColMajor => {
            // SAFETY: `a` holds the factors, `b` the identity
            getrs_solve(
                device,
                FlagTrans::N,
                n,
                n,
                a.view().as_ptr(),
                lda,
                pivots,
                b.view_mut().as_mut_ptr(),
                n,
                info,
            )?;
            // Transpose output matrix (the CPU thunk: on a non-failing `info`)
            let offset = a.view().layout().offset();
            // SAFETY: `a` is the caller's buffer, `b` the tight solution
            relayout2d(device, a.view_mut().raw_mut(), offset, [1, lda], b.view().raw(), 0, [1, n], [n, n], gate)
        },
        RowMajor => {
            // Check leading dimension(s): the CPU thunk's `-3` is a host check here
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack GETRI: illegal leading dimension of A (Fortran argument 3)"
            )?;
            // Allocate memory for temporary array(s) and transpose input matrices
            // SAFETY: `a` is a live operand block
            let mut packed = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
            // Call LAPACK function and adjust info
            // SAFETY: `packed` holds the factors, `b` the identity
            getrs_solve(
                device,
                FlagTrans::N,
                n,
                n,
                packed.ptr(),
                packed.ld(),
                pivots,
                b.view_mut().as_mut_ptr(),
                n,
                info,
            )?;
            // Transpose output matrix into the caller's row-major buffer
            let offset = a.view().layout().offset();
            // SAFETY: `a` is the caller's buffer, `b` the tight solution
            relayout2d(device, a.view_mut().raw_mut(), offset, [lda, 1], b.view().raw(), 0, [1, n], [n, n], gate)
        },
    }
}

impl<T> CusolverGetriDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat + CusolverScalar,
{
    unsafe fn driver_getri(
        device: &DeviceCuda,
        order: FlagOrder,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &Tensor<i32, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()> {
        // the generic solve takes `i64`; the builder's pivots stay `i32`
        let pivots = ipiv.view().astype::<i64>().into_owned();
        // SAFETY: the caller's contract is this function's
        unsafe { getri_work(device, order, n, a, lda, pivots.view().as_ptr(), info) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::lapack_solve::getrf::DGETRF;
    use crate::linalg::lapack_solve::getri::DGETRI;
    use rstsr::prelude::*;

    /// `A^-1 A = I` for the two orders: the factor is inverted through the
    /// solve against the identity, the solution relayed back into the caller's
    /// buffer (the CPU's in-place contract).
    #[test]
    fn the_inverse_multiplies_back_to_the_identity() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let values = vec![4.0f64, 2.0, 1.0, 2.0, 5.0, 3.0, 1.0, 3.0, 6.0];
        for desc in [[3usize, 3].c(), [3usize, 3].f()] {
            let a = rt::asarray((values.clone(), desc, &device)).into_dim::<Ix2>();
            let (lu, ipiv) = DGETRF::default().a(a.view()).build().rstsr_unwrap().run().rstsr_unwrap();
            let inv = DGETRI::default().a(lu.view()).ipiv(ipiv.view()).build().rstsr_unwrap().run().rstsr_unwrap();
            let host_inv: Vec<f64> = crate::transfer::d2h_full(inv.view().raw()).rstsr_unwrap();
            // the analytic inverse of the symmetric 3x3
            let a_h = [4.0f64, 2.0, 1.0, 2.0, 5.0, 3.0, 1.0, 3.0, 6.0];
            let det = 4.0 * (5.0 * 6.0 - 3.0 * 3.0) - 2.0 * (2.0 * 6.0 - 3.0 * 1.0) + 1.0 * (2.0 * 3.0 - 5.0 * 1.0);
            let cof = [
                5.0 * 6.0 - 3.0 * 3.0,
                -(2.0 * 6.0 - 1.0 * 3.0),
                2.0 * 3.0 - 5.0 * 1.0,
                -(2.0 * 6.0 - 1.0 * 3.0),
                4.0 * 6.0 - 1.0,
                -(4.0 * 3.0 - 2.0 * 1.0),
                2.0 * 3.0 - 5.0 * 1.0,
                -(4.0 * 3.0 - 2.0 * 1.0),
                4.0 * 5.0 - 2.0 * 2.0,
            ];
            // column-major storage: element (i, j) at j * 3 + i
            for j in 0..3 {
                for i in 0..3 {
                    // the inverse is symmetric, so the cofactor layout matches
                    let want = cof[j * 3 + i] / det;
                    let got = host_inv[j * 3 + i];
                    assert!((got - want).abs() < 1e-13, "({i}, {j}): {got} against {want} ({host_inv:?})");
                }
            }
            let _ = a_h;
        }
    }
}
