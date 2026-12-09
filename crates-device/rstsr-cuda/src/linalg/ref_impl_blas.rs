//! The per-slice functions of the linalg entries, line-for-line twins of the
//! same-named functions of `rstsr_linalg_traits::ref_impl_blas` (the CPU
//! functions cannot be shared: they are bound on `LapackDriverAPI`).
//!
//! The substitutions: the CPU thread-pool pin (`with_blas_num_threads`) has no
//! counterpart, and the in-place conjugation of `trsm_in_place` is the
//! device's `conj` kernel instead of a host function over the raw buffer.
//!
//! The eigh branch is the one split: the CPU's `ref_impl_eigh_simple_f` carries
//! both driver arms, while the CUDA drivers are bound per routine, so
//! `ref_impl_eigh_simple_f` (the `syevd` scalar) and
//! `ref_impl_eigh_generalized_f` (the `sygvd` scalar) are the two halves and
//! `ref_impl_eigh_f` dispatches on `b`.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cublas::blas3::trsm::CublasTrsmScalar;
use crate::driver_impl::cusolver::eigh::sygvd::CusolverSygvdScalar;
use crate::driver_impl::cusolver::solve::potrf::CusolverPotrfScalar;
use crate::dtype::CudaDType;
use crate::linalg::blas3::trsm::TRSM;
use crate::linalg::lapack_eigh::syevd::SYEVD;
use crate::linalg::lapack_eigh::sygvd::SYGVD;
use crate::linalg::lapack_solve::potrf::POTRF;
use crate::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::EighArgs_;

/* #region cholesky */

/// Factor one matrix slice and zero the other triangle (the twin of the CPU
/// `ref_impl_cholesky_f`); a failed matrix is NaN-filled, see
/// [`crate::linalg::poisoned`].
pub fn ref_impl_cholesky_f<T>(
    a: TensorReference<T, DeviceCuda, Ix2>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<T, DeviceCuda, Ix2>>
where
    T: CusolverPotrfScalar,
{
    let device = a.device().clone();
    let uplo = uplo.unwrap_or_else(|| match device.default_order() {
        RowMajor => Lower,
        ColMajor => Upper,
    });
    let task = || POTRF::default().a(a).uplo(uplo).build()?.run();
    let mut result = task()?;
    match uplo {
        Upper => triu(result.view_mut()),
        Lower => tril(result.view_mut()),
    };
    Ok(result.clone_to_mut())
}

/* #endregion */

/* #region cho_factor */

/// Factor one slice from the Cholesky decomposition in place (the twin of the
/// CPU `ref_impl_cho_factor_f`); with `clean`, the other triangle is zeroed.
pub fn ref_impl_cho_factor_f<T>(
    a: TensorReference<T, DeviceCuda, Ix2>,
    uplo: FlagUpLo,
    clean: bool,
) -> Result<TensorMutable<T, DeviceCuda, Ix2>>
where
    T: CusolverPotrfScalar,
{
    let task = || POTRF::default().a(a).uplo(uplo).build()?.run();
    let mut result = task()?;
    if clean {
        match uplo {
            Upper => triu(result.view_mut()),
            Lower => tril(result.view_mut()),
        };
    }
    Ok(result.clone_to_mut())
}

/// Solve from the Cholesky factors of one slice (the twin of the CPU
/// `ref_impl_cho_solve_f`): two triangular solves on `b`, overwritten in place
/// when mutable and in the device order, or in a work buffer written back.
pub fn ref_impl_cho_solve_f<'b, T>(
    c: TensorView<'_, T, DeviceCuda, Ix2>,
    uplo: FlagUpLo,
    b: TensorReference<'b, T, DeviceCuda, Ix2>,
) -> Result<TensorMutable<'b, T, DeviceCuda, Ix2>>
where
    T: CublasTrsmScalar,
{
    let device = b.device().clone();
    rstsr_assert!(
        device.same_device(c.device()),
        DeviceMismatch,
        "cho_solve: the factor and b are on different devices"
    )?;
    if b.view().shape()[0] == 0 || b.view().shape()[1] == 0 {
        return overwritable_convert(b);
    }
    let order = device.default_order();
    let mut y = overwritable_convert_with_order(b, order)?;
    match uplo {
        Lower => {
            trsm_in_place(c.view(), Lower, NoTrans, NonUnit, y.view_mut())?;
            trsm_in_place(c.view(), Lower, ConjTrans, NonUnit, y.view_mut())?;
        },
        Upper => {
            trsm_in_place(c.view(), Upper, ConjTrans, NonUnit, y.view_mut())?;
            trsm_in_place(c.view(), Upper, NoTrans, NonUnit, y.view_mut())?;
        },
    }
    // a mutable off-order b gets the solution written back
    Ok(y.clone_to_mut())
}

/* #endregion */

/* #region eigh */

/// What one eigensolver call returns: the real eigenvalues, and the
/// eigenvectors in `a`'s buffer unless only the values were asked for.
type EighOutput<'a, T> =
    (Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>, Option<TensorMutable<'a, T, DeviceCuda, Ix2>>);

/// Diagonalize one standard matrix slice (the standard branch of the CPU
/// `ref_impl_eigh_simple_f`): the driver by name (`"evd"` default; any other
/// name is refused). A `b` is refused, the generalized problem belongs to
/// `ref_impl_eigh_generalized_f`. With `eigvals_only`, `a` is scratch;
/// otherwise the eigenvectors are returned in `a`'s buffer. A failed matrix is
/// NaN-filled and recorded, or raised under the `linalg_check_info` flag.
pub fn ref_impl_eigh_simple_f<'a, T>(eigh_args: EighArgs_<'a, '_, DeviceCuda, T>) -> Result<EighOutput<'a, T>>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
{
    let EighArgs_ { a, b, uplo, eigvals_only, eig_type: _, subset_by_index, subset_by_value, driver } = eigh_args;
    // the generalized problem is the other branch's: refuse it rather than discard `b`
    rstsr_assert!(b.is_none(), InvalidValue, "eigh: the standard form takes no `b`")?;
    // the builder accepts a subset, but no driver computes one: refuse it rather than discard it
    rstsr_assert!(
        subset_by_index.is_none() && subset_by_value.is_none(),
        UnImplemented,
        "eigh: `subset_by_index` and `subset_by_value` are not implemented"
    )?;

    let jobz = if eigvals_only { 'N' } else { 'V' };
    let driver = driver.unwrap_or("evd");
    let (w, v) = match driver {
        "evd" => SYEVD::default().a(a).jobz(jobz).uplo(uplo).build()?.run()?,
        _ => rstsr_invalid!(driver)?,
    };
    match eigvals_only {
        true => Ok((w, None)),
        false => Ok((w, Some(v.clone_to_mut()))),
    }
}

/// Diagonalize one generalized slice `a v = λ b v` (the generalized branch of
/// the CPU `ref_impl_eigh_simple_f`); the driver by name (`"gvd"` default). A
/// missing `b` is refused, the standard problem belongs to
/// `ref_impl_eigh_simple_f`.
pub fn ref_impl_eigh_generalized_f<'a, T>(eigh_args: EighArgs_<'a, '_, DeviceCuda, T>) -> Result<EighOutput<'a, T>>
where
    T: CusolverSygvdScalar,
{
    let EighArgs_ { a, b, uplo, eigvals_only, eig_type, subset_by_index, subset_by_value, driver } = eigh_args;
    // the standard problem is the other branch's: refuse it before `b` is unwrapped
    rstsr_assert!(b.is_some(), InvalidValue, "eigh: the generalized form needs `b`")?;
    // the builder accepts a subset, but no driver computes one: refuse it rather than discard it
    rstsr_assert!(
        subset_by_index.is_none() && subset_by_value.is_none(),
        UnImplemented,
        "eigh: `subset_by_index` and `subset_by_value` are not implemented"
    )?;

    let jobz = if eigvals_only { 'N' } else { 'V' };
    let driver = driver.unwrap_or("gvd");
    let (w, v) = match driver {
        "gvd" => SYGVD::default().a(a).b(b.unwrap()).jobz(jobz).itype(eig_type).uplo(uplo).build()?.run()?,
        _ => rstsr_invalid!(driver)?,
    };
    match eigvals_only {
        true => Ok((w, None)),
        false => Ok((w, Some(v.clone_to_mut()))),
    }
}

/// Diagonalize one slice of either problem: by the presence of `b`, as the
/// CPU `ref_impl_eigh_simple_f` dispatches (the argument forms may carry
/// either).
pub fn ref_impl_eigh_f<'a, T>(eigh_args: EighArgs_<'a, '_, DeviceCuda, T>) -> Result<EighOutput<'a, T>>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar + CusolverSygvdScalar,
{
    if eigh_args.b.is_some() {
        ref_impl_eigh_generalized_f(eigh_args)
    } else {
        ref_impl_eigh_simple_f(eigh_args)
    }
}

/* #endregion */

/* #region solve_triangular */

/// Solve one triangular system in place on `b` (the twin of the CPU
/// `ref_impl_solve_triangular_f`).
pub fn ref_impl_solve_triangular_f<'b, T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    b: TensorReference<'b, T, DeviceCuda, Ix2>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'b, T, DeviceCuda, Ix2>>
where
    T: CublasTrsmScalar,
{
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
    let task = || TRSM::default().a(a.view()).b(b).uplo(uplo).build()?.run();
    let result = task()?;
    Ok(result.clone_to_mut())
}

/* #endregion */

/// One triangular solve in place on the contiguous `y`: `tri` is taken as it
/// is (one triangle is read), the system selected by `uplo`, `transa` and
/// `diag`. The call order follows `y`, as the `TRSM` builder computes it. An
/// off-order `tri` with the `ConjTrans` step runs as the conjugated `Trans`
/// solve instead — exact, and it saves the conj-transposed `tri` copy the
/// builder would materialize.
fn trsm_in_place<T>(
    tri: TensorView<'_, T, DeviceCuda, Ix2>,
    uplo: FlagUpLo,
    transa: FlagTrans,
    diag: FlagDiag,
    mut y: TensorViewMut<'_, T, DeviceCuda, Ix2>,
) -> Result<()>
where
    T: CublasTrsmScalar,
{
    let device = y.device().clone();
    // the TRSM builder picks the call order from b's preference
    let order = get_output_order(&[None, Some((y.c_prefer(), y.f_prefer()))], &[], device.default_order());
    let tri_in_order = match order {
        ColMajor => tri.f_prefer(),
        RowMajor => tri.c_prefer(),
    };
    let step = |transa: FlagTrans, y: TensorViewMut<'_, T, DeviceCuda, Ix2>| -> Result<()> {
        let task =
            || TRSM::default().a(tri).b(TensorReference::from(y)).uplo(uplo).diag(diag).transa(transa).build()?.run();
        task()?.clone_to_mut();
        Ok(())
    };
    match transa {
        ConjTrans if !tri_in_order => {
            // Aᴴ x = y as x = conj((Aᵀ)⁻¹ conj(y)); the conjugation is exact
            conj_in_place(y.view_mut())?;
            step(Trans, y.view_mut())?;
            conj_in_place(y.view_mut())?;
        },
        _ => step(transa, y)?,
    }
    Ok(())
}

/// Conjugate `y` in place (the CPU `conj_elem` loop, as one kernel launch).
fn conj_in_place<T>(mut y: TensorViewMut<'_, T, DeviceCuda, Ix2>) -> Result<()>
where
    T: CublasTrsmScalar,
{
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the kernel overwrites every element of `y`
    let raw = unsafe { &mut *(y.raw_mut() as *mut CudaBuffer<T> as *mut CudaBuffer<MaybeUninit<T>>) };
    OpConjAPI::op_muta(y.device(), raw, y.layout())
}
