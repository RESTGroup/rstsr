//! The CUDA `sysv` translation: the twin of `driver_impl/lapack/solve/sysv.rs`
//! (ADR-0009). The CPU calls one routine, `?sysv`; cuSOLVER has no such
//! combined entry, so the device composes the two halves the generic API
//! splits — the typed `?sytrf` factorization ([`crate::driver_impl::cusolver
//! ::solve::sytrf::sytrf_factor`], i32 pivots, the call's own `info`) and the
//! generic `cusolverDnXsytrs` solve (`sytrs_solve`, i64 pivots, argument-only
//! `info`) — under the CPU thunk's layout branch: a row-major pair is relaid
//! out into tight column-major scratches once, both calls run on them, and
//! both operands are written back on a non-failing `info`.
//!
//! Both halves follow the route gate: where the loaded library exports the
//! generic entries (CUDA 13.4), the factorization is `cusolverDnXsytrf` or
//! `cusolverDnXhetrf` and the solve `Xsytrs`/`Xhetrs`, all on the generic API's
//! 64-bit pivots; otherwise the legacy typed `?sytrf` and the generic
//! `Xsytrs`, with the pivots widened to i64 with `astype` between them (the
//! CPU's `?sysv` keeps them i32 and hands them back). The Hermitian complex
//! form is the generic `Xhetrf` + `Xhetrs` pair or a refusal — the legacy
//! complex `?sytrf` factors the symmetric matrix.
//!
//! The substitutions the device forces: the solve's `info` cannot share the
//! factorization's slot (a singular factor is the factorization's positive
//! `info`, the solve's is `-i` only), so it gets its own slot, reported on
//! `b`; and `nrhs == 0` skips the solve altogether instead of passing a dummy
//! `B` that `?sysv` would ignore.
//!
//! On the tested CUDA 13.4 route, `Xsytrs`/`Xhetrs` synchronously copy device pivots to host
//! through the legacy stream on entry. A nonempty solve drains the execution stream before entry
//! to order the pivot producer, then drains the legacy stream on success and error as an explicit
//! sanitizer-ordering barrier. This is a vendor-ordering exception, not an `info` readback
//! (ADR-0013).

use crate::cusolver_wrap::x_symbol::hermitian_solve_available;
use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
#[cfg(rstsr_hip)]
use crate::driver_impl::cusolver::solve::sytrf::reject_nonfinite_sytrf_input;
use crate::driver_impl::cusolver::solve::sytrf::{sytrf_factor, CusolverSytrfScalar};
use crate::driver_impl::cusolver::solve::xhetrf::{xhetrf_available, xhetrf_factor};
use crate::driver_impl::cusolver::solve::xhetrs::hetrs_solve;
use crate::driver_impl::cusolver::solve::xsytrf::{xsytrf_available, xsytrf_factor};
use crate::driver_impl::cusolver::solve::xsytrs::sytrs_solve;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::linalg::lapack_solve::sysv::CusolverSysvDriverAPI;
use crate::linalg::layout::{pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
use num::Complex;

/// Drain the legacy stream used by `Xsytrs`/`Xhetrs` for their pivot copy.
#[cfg(not(rstsr_hip))]
fn synchronize_legacy_stream(device: &DeviceCuda) -> Result<()> {
    device.stream().inner().context().bind_to_thread().map_err(crate::error::map_driver_error)?;
    // SAFETY: null is the legacy-stream sentinel in the context bound above.
    crate::error::map_driver_result(unsafe {
        cudarc::driver::result::stream::synchronize(cudarc::driver::result::stream::null())
    })
}

/// The factorization half of the composition: the generic entries where the
/// library exports them (`Xhetrf` for the Hermitian complex form, `Xsytrf` for
/// the symmetric one), the legacy typed `?sytrf` otherwise. The returned
/// tensor is the generic solve's 64-bit pivots; the seam's `ipiv` takes the
/// narrowed form either way.
///
/// # Safety
/// `a` is the `[n, n]` column-major operand through `lda`, live on the
/// device's stream; `ipiv` has `n` entries.
unsafe fn factorize<T, const HERMITIAN: bool>(
    device: &DeviceCuda,
    uplo: FlagUpLo,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
    info: &InfoSlot,
) -> Result<Tensor<i64, DeviceCuda, Ix1>>
where
    T: CudaBlasFloat + CusolverSytrfScalar + CusolverScalar,
{
    let hermitian = HERMITIAN && T::IS_COMPLEX;
    let generic = if hermitian {
        // the Hermitian route is the generic pair: both entries or a refusal
        rstsr_assert!(
            xhetrf_available() && hermitian_solve_available(),
            UnImplemented,
            "{}",
            crate::backend::SOLVER_XHETRF_MISSING
        )?;
        true
    } else {
        xsytrf_available()
    };
    if !generic {
        // SAFETY: the caller's operand contract
        unsafe { sytrf_factor(device, uplo, n, a, lda, ipiv.as_mut_ptr(), info)? };
        return Ok(ipiv.view().astype::<i64>().into_owned());
    }
    let mut pivots: Tensor<i64, DeviceCuda, Ix1> = zeros_f(([n], device))?.into_dim::<Ix1>();
    // SAFETY: the caller's operand contract
    unsafe {
        if hermitian {
            xhetrf_factor(device, uplo, n, a, lda, pivots.as_mut_ptr(), info)?;
        } else {
            xsytrf_factor(device, uplo, n, a, lda, pivots.as_mut_ptr(), info)?;
        }
    }
    // the seam's pivots are the legacy pair's i32: narrowed from the generic
    // entry's 64-bit signed pivots (negative for a 2x2 block), then copied
    // into the caller's tensor
    let narrowed = pivots.view().astype::<i32>().into_owned();
    ipiv.assign_f(&narrowed)?;
    Ok(pivots)
}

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
        #[cfg(rstsr_hip)]
        if nrhs > 0 {
            if core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>() {
                return Err(rstsr_error!(
                    UnImplemented,
                    "HIP SYSV: refusing the f64 solve with a right-hand side before factorization: \
                     hipSOLVER's Xsytrs solve returns NaN with success status on the established f64 \
                     factorization systems; f64 nrhs == 0 factor-only remains supported"
                ));
            }
            if core::any::TypeId::of::<T>() == core::any::TypeId::of::<Complex<f64>>()
                || core::any::TypeId::of::<T>() == core::any::TypeId::of::<Complex<f32>>()
            {
                let label =
                    if core::any::TypeId::of::<T>() == core::any::TypeId::of::<Complex<f64>>() { "c64" } else { "c32" };
                if HERMI {
                    return Err(rstsr_error!(
                        UnImplemented,
                        "HIP HESV: refusing the {label} complex Hermitian solve before factorization: \
                         hipSOLVER lacks Xhetrf/Xhetrs; factor-only is also unavailable because Xhetrf \
                         is absent"
                    ));
                }
                return Err(rstsr_error!(
                    UnImplemented,
                    "HIP SYSV: refusing the {label} solve with a right-hand side before factorization: \
                     hipSOLVER's Xsytrs solve returns NaN with success status for complex-symmetric \
                     systems at the manifest-family fixture through the lower triangle once nrhs >= 3 \
                     (nrhs 1..=2 pass; finite synthetic controls pass for all nrhs); {label} nrhs == 0 \
                     factor-only remains supported"
                ));
            }
        }
        // the CPU thunk checks A's leading dimension before anything runs; B's
        // was validated by the builder's `testify_ld` before the factorization
        // (the seam does not carry it)
        rstsr_assert!(lda >= n, InvalidLayout, "Lapack SYSV: illegal leading dimension of A (Fortran argument 5)")?;
        #[cfg(rstsr_hip)]
        reject_nonfinite_sytrf_input(a.view())?;
        // Allocate memory for temporary array(s) and transpose input matrices
        // SAFETY: `a` is a live operand block
        let mut packed_a = unsafe { pack_r2c(device, order, a.view_mut(), "A")? };
        // Call LAPACK function and adjust info: the factorization's `info` is
        // the call's (a positive value is a singular `D`, and fails the outputs)
        // SAFETY: `packed_a` is the operand as the routine sees it
        let ipiv64 = unsafe { factorize::<T, HERMI>(device, uplo, n, packed_a.ptr(), packed_a.ld(), ipiv, info)? };
        if nrhs > 0 {
            // SAFETY: `b` is a live operand block
            let mut packed_b = unsafe { pack_r2c(device, order, b.view_mut(), "B")? };
            // the solve's `info` is argument-only, so it has its own slot
            let solve_info = InfoSlot::new_f(device.stream(), "Lapack SYSV", InfoRule::AnyNonzero)?;
            // The vendor entry reads pivots through the legacy stream, which is not ordered with
            // this non-blocking execution stream.
            #[cfg(not(rstsr_hip))]
            crate::sync::synchronize_f(device)?;
            // SAFETY: both packed operands are the factors and the right-hand side
            let solve_result = unsafe {
                if HERMI && T::IS_COMPLEX {
                    hetrs_solve(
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
                    )
                } else {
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
                    )
                }
            };
            // Drain the legacy stream on both outcomes as the pivot copy's sanitizer-ordering
            // barrier.
            #[cfg(not(rstsr_hip))]
            let legacy_sync = synchronize_legacy_stream(device);
            solve_result?;
            #[cfg(not(rstsr_hip))]
            legacy_sync?;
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cusolver_wrap::route::{forced_gate, Gate};
    use crate::linalg::lapack_solve::sysv::{DSYSV, ZHESV, ZSYSV};
    use num::Complex;
    use rstsr::prelude::*;

    /// Solve one 2 x 2 complex system through the composed driver on the
    /// pinned route, returning the row-major solution.
    fn solve(symmetric: bool, pin: Option<Gate>) -> Result<Vec<Complex<f64>>> {
        let _pin = pin.map(forced_gate);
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
            false => ZHESV::default().a(a.view()).b(b.view()).uplo(Lower).build()?.run()?.2,
        };
        let view = x.view();
        let contig = view.to_contig(RowMajor);
        DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(contig.storage())
    }

    /// The two complex forms are different factorizations of different
    /// operands: the symmetric `A x = b` solves through `Xsytrf`/`Xsytrs` and
    /// the Hermitian one through `Xhetrf`/`Xhetrs`, each exactly (a Hermitian
    /// solve through the symmetric route would return the transpose system's
    /// answer, and neither is the other's).
    #[test]
    fn the_symmetric_and_hermitian_forms_are_solved_apart() {
        if !crate::registry::is_available() {
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            // A = [[2, 1+i], [1+i, 3]], b = (1, 0): det = 6 - 2i
            let x = solve(true, None).rstsr_unwrap();
            assert!((x[0] - Complex::new(0.45, 0.15)).norm() < 1e-12, "{x:?}");
            assert!((x[1] - Complex::new(-0.1, -0.2)).norm() < 1e-12, "{x:?}");
            // A = [[2, 1+i], [1-i, 3]], b = (1, 0): det = 4
            let x = solve(false, None).rstsr_unwrap();
            assert!((x[0] - Complex::new(0.75, 0.0)).norm() < 1e-12, "{x:?}");
            assert!((x[1] - Complex::new(-0.25, 0.25)).norm() < 1e-12, "{x:?}");
        }
        #[cfg(rstsr_hip)]
        {
            // HIP refuses every complex SYSV solve with a right-hand side (the vendor
            // silent-NaN case), and the Hermitian form never falls back to ?sytrf.
            let err = solve(true, None).expect_err("HIP refuses c64 symmetric solve with a right-hand side");
            assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
            let msg = format!("{err:?}");
            assert!(msg.contains("c64") && msg.contains("manifest-family") && msg.contains("nrhs >= 3"), "{msg}");
            let err = solve(false, None).expect_err("HIP refuses the Hermitian solve before any ?sytrf fallback");
            assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
            let msg = format!("{err:?}");
            assert!(msg.contains("Xhetrf") && msg.contains("Xhetrs"), "{msg}");
            assert!(msg.contains("factor-only is also unavailable"), "{msg}");
            assert!(!msg.contains("factor-only remains supported"), "{msg}");
        }
    }

    /// The f64 refusal is the established direct-FFI vendor failure, not the
    /// complex manifest-family threshold; its message must say so.
    #[test]
    #[cfg(rstsr_hip)]
    fn f64_sysv_refusal_names_its_established_failure() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
        let b = rt::asarray((vec![1.0f64, 0.0], [2usize, 1].c(), &device)).into_dim::<Ix2>();
        let err = DSYSV::default()
            .a(a.view())
            .b(b.view())
            .uplo(Lower)
            .build()
            .rstsr_unwrap()
            .run()
            .err()
            .unwrap_or_else(|| panic!("HIP must refuse the f64 solve with a right-hand side"));
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
        let msg = format!("{err:?}");
        assert!(msg.contains("f64") && msg.contains("established"), "{msg}");
        assert!(!msg.contains("nrhs >= 3"), "the f64 message must not claim the complex threshold: {msg}");
    }

    /// Both arms answer the same system: the generic pair and the legacy
    /// factorization followed by the generic solve agree, and the pinned
    /// legacy arm refuses the Hermitian form it cannot factor.
    #[test]
    fn the_two_arms_agree_and_the_legacy_one_refuses_the_hermitian_form() {
        if !crate::registry::is_available() {
            return;
        }
        if !xsytrf_available() {
            eprintln!("skip: the loaded cuSOLVER has no Xsytrf entry");
            return;
        }
        let generic = solve(true, Some(Gate::Generic)).rstsr_unwrap();
        let legacy = solve(true, Some(Gate::Legacy)).rstsr_unwrap();
        for (generic, legacy) in generic.iter().zip(&legacy) {
            assert!((generic - legacy).norm() < 1e-12, "{generic:?} vs {legacy:?}");
        }
        let err = solve(false, Some(Gate::Legacy)).expect_err("the legacy arm has no Hermitian route");
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    }

    /// `nrhs == 0` factorizes only: the row-major arm still writes the factors
    /// back, and the zero-column `B` is untouched.
    #[test]
    fn zero_right_hand_sides_factor_only() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((vec![4.0f64, 2.0, 2.0, 3.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
        let b = rt::asarray((Vec::<f64>::new(), [2usize, 0].c(), &device)).into_dim::<Ix2>();
        let (a, ipiv, b) =
            DSYSV::default().a(a.view()).b(b.view()).uplo(Lower).build().rstsr_unwrap().run().rstsr_unwrap();
        let host_a: Vec<f64> = crate::transfer::d2h_full(a.view().raw()).rstsr_unwrap();
        assert_ne!(host_a, vec![4.0, 2.0, 2.0, 3.0], "the factors are written back");
        let pivots: Vec<i32> = crate::transfer::d2h_full(ipiv.view().raw()).rstsr_unwrap();
        assert_eq!(pivots.len(), 2);
        assert_eq!(b.view().shape(), &[2, 0]);
    }
}
