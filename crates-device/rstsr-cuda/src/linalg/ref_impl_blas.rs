//! The per-slice functions of the linalg entries, line-for-line twins of the
//! same-named functions of `rstsr_linalg_traits::ref_impl_blas` (the CPU
//! functions cannot be shared: they are bound on `LapackDriverAPI`).
//!
//! The substitutions: the CPU thread-pool pin (`with_blas_num_threads`) has no
//! counterpart, and the in-place conjugation of `trsm_in_place` is the
//! device's `conj` kernel instead of a host function over the raw buffer.
//!
//! The eigh branch is the one split: the CPU's `ref_impl_eigh_simple_f` carries
//! both driver arms, while the device drivers are bound per routine, so
//! `ref_impl_eigh_simple_f` (the `syevd` scalar) and
//! `ref_impl_eigh_generalized_f` (the `sygvd` scalar) are the two halves and
//! `ref_impl_eigh_f` dispatches on `b`.

use crate::buffer::CudaBuffer;
use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cublas::blas3::trsm::CublasTrsmScalar;
use crate::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use crate::driver_impl::cusolver::eigh::sygvd::CusolverSygvdScalar;
use crate::driver_impl::cusolver::qr::orgqr::CusolverOrgqrScalar;
use crate::driver_impl::cusolver::solve::sytrf::CusolverSytrfScalar;
use crate::dtype::{CudaArith, CudaDType};
use crate::kernels::reduce_unary::ReduceAcc;
use crate::linalg::blas3::trsm::TRSM;
use crate::linalg::lapack_eig::geev::GEEV;
use crate::linalg::lapack_eigh::syevd::SYEVD;
use crate::linalg::lapack_eigh::sygvd::SYGVD;
use crate::linalg::lapack_qr::geqrf::GEQRF;
use crate::linalg::lapack_qr::orgqr::ORGQR;
use crate::linalg::lapack_solve::gesv::GESV;
use crate::linalg::lapack_solve::getrf::GETRF;
use crate::linalg::lapack_solve::getri::GETRI;
use crate::linalg::lapack_solve::potrf::POTRF;
use crate::linalg::lapack_solve::sysv::SYSV;
use crate::linalg::lapack_solve::sytrf::SYTRF;
use crate::linalg::lapack_svd::gesvd::{CusolverGesvdDriverAPI, GESVD_Builder, GESVD};
use crate::linalg::pivots::{ldl_split, lu_permutation, lu_pl_into, permute_rows, slogdet_from_factors};
use crate::linalg::poison::with_slice_index;
use crate::prelude_dev::*;
use num::{Complex, Float, FromPrimitive, Zero};
use rstsr_blas_traits::lapack_lstsq::GELSD_;
use rstsr_linalg_traits::prelude_dev::EighArgs_;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{EigSide, PinvResult, QrMode, SVDArgs_};

/* #region cholesky */

/// Factor one matrix slice and zero the other triangle (the twin of the CPU
/// `ref_impl_cholesky_f`); a failed matrix is NaN-filled, see
/// [`crate::linalg::poisoned`].
pub fn ref_impl_cholesky_f<T>(
    a: TensorReference<T, DeviceCuda, Ix2>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<T, DeviceCuda, Ix2>>
where
    T: CudaBlasFloat + CusolverScalar,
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
    T: CudaBlasFloat + CusolverScalar,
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

/// Diagonalize one standard nonsymmetric matrix slice. Left vectors are
/// refused by the builder; a failed slice follows the device info contract.
#[allow(clippy::type_complexity)]
pub fn ref_impl_eig_simple_f<T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    left: bool,
    right: bool,
) -> Result<(
    Tensor<Complex<T::Real>, DeviceCuda, Ix1>,
    Option<Tensor<Complex<T::Real>, DeviceCuda, Ix2>>,
    Option<Tensor<Complex<T::Real>, DeviceCuda, Ix2>>,
)>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let (w, vr) = GEEV::default().a(a).left(left).right(right).build()?.run()?;
    Ok((w, None, vr))
}

/// Diagonalize one slice while retaining its info for final-output reporting.
#[allow(clippy::type_complexity)]
pub(in crate::linalg) fn ref_impl_eig_simple_with_info_f<T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    left: bool,
    right: bool,
) -> Result<(
    (
        Tensor<Complex<T::Real>, DeviceCuda, Ix1>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, Ix2>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, Ix2>>,
    ),
    crate::linalg::info::InfoSlot,
)>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let ((w, vr), info) = GEEV::default().a(a).left(left).right(right).build()?.internal_run_with_info()?;
    Ok(((w, None, vr), info))
}

/// n-dim `eig`/`eigvals` of the standard problem over every square stack
/// slice (the standard branch of the CPU
/// [`ref_impl_eig_nd_f`](rstsr_linalg_traits::ref_impl_blas::ref_impl_eig_nd_f)):
/// the two matrix axes are the last two shape axes under a row-major device,
/// the first two under a column-major one; the rest is the batch.
/// `left`/`right` select the eigenvector blocks; `homogeneous` gives the
/// `(alpha, beta)` spectrum stacked on the second-to-last axis `(..., 2, n)`
/// (`beta` identically one) instead of the eigenvalues `(..., n)`.
///
/// A `b`, a left or both-sided request, and so every generalized form return
/// `UnImplemented` before any conversion, empty inputs included — the
/// declared device exception to the CPU walker, which dispatches the
/// `GGEV` arms too. `entry` names the calling entry (`"eig"` or
/// `"eigvals"`) in the error messages.
#[allow(clippy::type_complexity)]
pub fn ref_impl_eig_nd_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: Option<TensorReference<'_, T, DeviceCuda, IxD>>,
    side: EigSide,
    homogeneous: bool,
    entry: &str,
) -> Result<(
    Tensor<Complex<T::Real>, DeviceCuda, IxD>,
    Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>>,
    Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>>,
)>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    rstsr_assert!(
        b.is_none() && !matches!(side, EigSide::Left | EigSide::Both),
        UnImplemented,
        "{entry}: generalized and left/both-sided problems are not implemented on {}",
        crate::backend::BACKEND
    )?;
    let right = side.wants_right();
    let device = a.device().clone();
    let order = device.default_order();
    let mut converted = overwritable_convert_with_order(a, order)?;
    let stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let inner = stack.inner_shape();
    rstsr_assert_eq!(
        inner[0],
        inner[1],
        InvalidLayout,
        "{entry}: matrix a must be square, got {}x{}",
        inner[0],
        inner[1]
    )?;
    let n = inner[0];
    let w_inner = if homogeneous { vec![2, n] } else { vec![n] };
    let mut w: Tensor<Complex<T::Real>, DeviceCuda, IxD> =
        zeros_f((stack_shape(stack.batch_shape(), &w_inner, order), &device))?;
    let mut vr: Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>> =
        if right { Some(zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?) } else { None };
    if n == 0 || stack.is_empty() {
        return Ok((w, None, vr));
    }
    let w_stack = StackLayout::new(w.layout(), if homogeneous { 2 } else { 1 }, order)?;
    let vr_stack = vr.as_ref().map(|v| StackLayout::new(v.layout(), 2, order)).transpose()?;
    for i in 0..stack.len() {
        with_slice_index(i, || {
            let a_slice = stack_slice_at_mut(converted.view_mut(), &stack, i)?.into_dim::<Ix2>();
            let ((w_i, _, vr_i), info) = ref_impl_eig_simple_with_info_f(a_slice.into(), false, right)?;
            let mut dst = stack_slice_at_mut(w.view_mut(), &w_stack, i)?;
            if homogeneous {
                let beta: Tensor<Complex<T::Real>, DeviceCuda, Ix1> = ones_f(([n], &device))?.into_dim::<Ix1>();
                let mut dst = dst.view_mut().into_dim::<Ix2>();
                dst.i_mut((0, ..)).assign_f(w_i)?;
                dst.i_mut((1, ..)).assign_f(beta)?;
            } else {
                dst.view_mut().into_dim::<Ix1>().assign_f(w_i)?;
            }
            if let (Some(dst), Some(v_i)) = (vr.as_mut(), vr_i) {
                stack_slice_at_mut(dst.view_mut(), vr_stack.as_ref().unwrap(), i)?.into_dim::<Ix2>().assign_f(v_i)?;
            }
            info.report(&device, dst.view())?;
            if let Some(vr_i) = vr.as_ref() {
                let dst = stack_slice_at(vr_i.view(), vr_stack.as_ref().unwrap(), i)?;
                info.report(&device, dst)?;
            }
            Ok::<(), Error>(())
        })?;
    }
    Ok((w, None, vr))
}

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

/* #region lu */

/// LU factorization of one 2-D slice (the twin of the CPU
/// `ref_impl_lu_factor_f`): the packed factors and the 0-based pivots as
/// `usize` (the CPU's public pivot type; one `astype` kernel on the device).
/// The CPU's third return value, LAPACK's `info`, is the factorization's
/// own record here: a singular `U` is the `lu`-with-`info` builder's
/// `NegativeOnly` rule, and this function takes the poison-free `run`.
#[allow(clippy::type_complexity)]
pub fn ref_impl_lu_factor_f<'a, T>(
    a: TensorReference<'a, T, DeviceCuda, Ix2>,
) -> Result<(TensorMutable<'a, T, DeviceCuda, Ix2>, Tensor<usize, DeviceCuda, Ix1>)>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let (lu, ipiv) = GETRF::default().a(a).build()?.run_with_info()?;
    let piv = ipiv.view().astype::<usize>().into_owned();
    Ok((lu, piv))
}

/// `lu` factors of one slice, written into pre-zeroed buffers (the twin of the
/// CPU `ref_impl_lu_into_f`): the scratch `a` factored in place, the row
/// indices in `p: (M,)`, `U` in `u: (K, N)` and `L` in `l: (M, K)` — or the
/// permuted `P L` when `permute_l` is set.
pub fn ref_impl_lu_into_f<T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    mut p: TensorMut<'_, usize, DeviceCuda, Ix1>,
    mut l: TensorMut<'_, T, DeviceCuda, Ix2>,
    mut u: TensorMut<'_, T, DeviceCuda, Ix2>,
    permute_l: bool,
) -> Result<()>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let device = a.device().clone();
    let (lu, ipiv) = ref_impl_lu_factor_f(a)?;
    let m = p.shape()[0];
    // SAFETY: `lu_permutation` initializes every entry
    let mut perm: Tensor<usize, DeviceCuda, Ix1> = unsafe { empty_f(([m], &device))?.into_dim::<Ix1>() };
    lu_permutation(&device, ipiv.view(), m, perm.view_mut())?;
    p.assign_f(perm.view())?;

    let k = l.shape()[1];
    let lu = lu.view();
    u.assign_f(lu.i((..k, ..)))?;
    triu(u.view_mut());
    lu_pl_into(&device, lu, permute_l.then_some(perm.view()), l.view_mut())?;
    Ok(())
}

/// The solve of one slice (the twin of the CPU `lu_solve_in_place`).
fn lu_solve_in_place<T>(
    l: TensorView<'_, T, DeviceCuda, Ix2>,
    u: TensorView<'_, T, DeviceCuda, Ix2>,
    ipiv: TensorView<'_, usize, DeviceCuda, Ix1>,
    trans: FlagTrans,
    swaps_first: bool,
    mut y: TensorViewMut<'_, T, DeviceCuda, Ix2>,
) -> Result<()>
where
    T: CublasTrsmScalar,
{
    let device = y.device().clone();
    if swaps_first {
        permute_rows(&device, ipiv, y.view_mut(), true)?;
        trsm_in_place(l, Lower, trans, Unit, y.view_mut())?;
        trsm_in_place(u, Upper, trans, NonUnit, y.view_mut())?;
    } else {
        trsm_in_place(u, Upper, trans, NonUnit, y.view_mut())?;
        trsm_in_place(l, Lower, trans, Unit, y.view_mut())?;
        permute_rows(&device, ipiv, y, false)?;
    }
    Ok(())
}

/// Solve from the LU factors of one slice (the twin of the CPU
/// `ref_impl_lu_solve_f`): `l` unit lower triangular and `u` upper
/// triangular, `ipiv` the 0-based pivots as `usize`, `b` the `(N, K)`
/// right-hand side — overwritten in place when mutable and in the device
/// order, or in a contiguous work buffer written back into `b`. `trans`
/// selects `A x = b`, `Aᵀ x = b` or `Aᴴ x = b`; a singular `U` gives `inf` /
/// `NaN`.
pub fn ref_impl_lu_solve_f<'b, T>(
    l: TensorView<'_, T, DeviceCuda, Ix2>,
    u: TensorView<'_, T, DeviceCuda, Ix2>,
    ipiv: TensorView<'_, usize, DeviceCuda, Ix1>,
    b: TensorReference<'b, T, DeviceCuda, Ix2>,
    trans: FlagTrans,
) -> Result<TensorMutable<'b, T, DeviceCuda, Ix2>>
where
    T: CublasTrsmScalar,
{
    let device = b.device().clone();
    rstsr_assert!(
        device.same_device(l.device()) && device.same_device(u.device()),
        DeviceMismatch,
        "lu_solve: the factors and b are on different devices"
    )?;
    let swaps_first = match trans {
        NoTrans => true,
        Trans | ConjTrans => false,
        _ => rstsr_invalid!(trans)?,
    };
    if b.view().shape()[0] == 0 || b.view().shape()[1] == 0 {
        return overwritable_convert(b);
    }
    let order = device.default_order();
    let mut y = overwritable_convert_with_order(b, order)?;
    lu_solve_in_place(l, u, ipiv, trans, swaps_first, y.view_mut())?;
    // a mutable off-order b gets the solution written back
    Ok(y.clone_to_mut())
}

/* #endregion */

/* #region det */

/// Determinant of one 2-D slice: `?getrf` then the one-thread `slogdet`
/// kernel, which writes the CPU `blas_impl_det_f`'s
/// `sign * logabsdet.exp()` — the value stays a device scalar (the CPU
/// computes it on the host).
pub fn ref_impl_det_f<T>(a: TensorReference<'_, T, DeviceCuda, Ix2>) -> Result<Tensor<T, DeviceCuda, Ix0>>
where
    T: CudaBlasFloat + CusolverScalar,
    T::Real: CudaDType,
{
    let device = a.device().clone();
    let mut out: Tensor<T, DeviceCuda, Ix0> = zeros_f(([], &device))?.into_dim::<Ix0>();
    let n = a.shape()[0];
    // an empty matrix has determinant one (the CPU's empty product)
    if n == 0 {
        out.view_mut().fill(T::one());
        return Ok(out);
    }
    let (lu, ipiv) = GETRF::default().a(a).build()?.run()?;
    // SAFETY: `out` is a live device scalar of this stream
    unsafe { slogdet_from_factors(&device, lu.view(), ipiv.view(), None, None, Some(out.view_mut().as_mut_ptr())) }?;
    Ok(out)
}

/// Sign and log-absolute determinant of one 2-D slice: the twin of the CPU
/// `ref_impl_slogdet_f`, with both values as device scalars (the CPU returns
/// host values; the device keeps them for the stacking entry).
#[allow(clippy::type_complexity)]
pub fn ref_impl_slogdet_f<T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
) -> Result<(Tensor<T, DeviceCuda, Ix0>, Tensor<T::Real, DeviceCuda, Ix0>)>
where
    T: CudaBlasFloat + CusolverScalar,
    T::Real: CudaDType,
{
    let device = a.device().clone();
    let mut sign: Tensor<T, DeviceCuda, Ix0> = zeros_f(([], &device))?.into_dim::<Ix0>();
    let mut logabs: Tensor<T::Real, DeviceCuda, Ix0> = zeros_f(([], &device))?.into_dim::<Ix0>();
    let n = a.shape()[0];
    // an empty matrix: sign one, log-determinant zero
    if n == 0 {
        sign.view_mut().fill(T::one());
        return Ok((sign, logabs));
    }
    let (lu, ipiv) = GETRF::default().a(a).build()?.run()?;
    // SAFETY: both outputs are live device scalars of this stream
    unsafe {
        slogdet_from_factors(
            &device,
            lu.view(),
            ipiv.view(),
            Some(sign.view_mut().as_mut_ptr()),
            Some(logabs.view_mut().as_mut_ptr()),
            None,
        )
    }?;
    Ok((sign, logabs))
}

/// n-dim `slogdet` over the batch dims (the twin of the CPU
/// `ref_impl_slogdet_nd_f`): each per-slice scalar is copied into its slot of
/// the batch-shaped outputs, so no host value is involved.
#[allow(clippy::type_complexity)]
pub fn ref_impl_slogdet_nd_f<T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
) -> Result<(Tensor<T, DeviceCuda, IxD>, Tensor<T::Real, DeviceCuda, IxD>)>
where
    T: CudaBlasFloat + CusolverScalar,
    T::Real: CudaDType,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(
        inner_shape[0],
        inner_shape[1],
        InvalidLayout,
        "linalg: expected square matrices, got {}x{}",
        inner_shape[0],
        inner_shape[1]
    )?;

    let mut sign: Tensor<T, DeviceCuda, IxD> = zeros_f((stack.batch_shape().to_vec(), &device))?;
    let mut logabsdet: Tensor<T::Real, DeviceCuda, IxD> = zeros_f((stack.batch_shape().to_vec(), &device))?;
    let sign_stack = StackLayout::new(sign.view().layout(), 0, order)?;
    let log_stack = StackLayout::new(logabsdet.view().layout(), 0, order)?;
    for i in 0..stack.len() {
        let slice = stack_slice_at(a.view(), &stack, i)?.into_dim::<Ix2>();
        let (s, l) = with_slice_index(i, || ref_impl_slogdet_f(slice.into()))?;
        let mut sign_slice = stack_slice_at_mut(sign.view_mut(), &sign_stack, i)?;
        sign_slice.assign_f(s.view())?;
        let mut log_slice = stack_slice_at_mut(logabsdet.view_mut(), &log_stack, i)?;
        log_slice.assign_f(l.view())?;
    }
    Ok((sign, logabsdet))
}

/* #endregion */

/* #region inv */

/// Invert one 2-D slice (the twin of the CPU `ref_impl_inv_f`): `?getrf` then
/// `?getri` on the same factor.
pub fn ref_impl_inv_f<T>(a: TensorReference<'_, T, DeviceCuda, Ix2>) -> Result<TensorMutable<'_, T, DeviceCuda, Ix2>>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let task = || {
        let (mut a, ipiv) = GETRF::default().a(a).build()?.run()?;
        GETRI::default().a(a.view_mut()).ipiv(ipiv.view()).build()?.run()?;
        Ok(a.clone_to_mut())
    };
    task()
}

/* #endregion */

/* #endregion */

/* #region ldl */

/// Factor one matrix slice and split the factors (the twin of the CPU
/// `ref_impl_ldl_into_f`). The CPU's host-side pivot loop is the device's
/// `ldl_split` kit, and a singular factor stays data: the slot's
/// `NegativeOnly` rule fails only an illegal call, and the exactly-zero
/// pivot on the diagonal of `d` is the `ldl` contract.
pub fn ref_impl_ldl_into_f<T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    hermitian: bool,
    uplo: FlagUpLo,
    mut lu: TensorMut<'_, T, DeviceCuda, Ix2>,
    mut d: TensorMut<'_, T, DeviceCuda, Ix2>,
    mut perm: TensorMut<'_, usize, DeviceCuda, Ix1>,
) -> Result<()>
where
    T: CudaBlasFloat + CusolverSytrfScalar,
{
    let device = a.device().clone();
    let (ldu, ipiv) = match hermitian {
        // `a` is handed over as-is so an in-order mutable slice is factored
        // in place (a view here would copy and leave the caller's input)
        false => SYTRF::<_, false>::default().a(a).uplo(uplo).build()?.run_with_info()?,
        true => SYTRF::<_, true>::default().a(a).uplo(uplo).build()?.run_with_info()?,
    };
    let lower = uplo == Lower;
    ldl_split(&device, ldu.view(), ipiv.view(), lu.view_mut(), d.view_mut(), perm.view_mut(), lower, hermitian)
}

/* #endregion */

/* #region solve_general */

/// Solve one `a x = b` slice by the composed factorization + solve pair (the
/// twin of the CPU `ref_impl_solve_general_f`).
pub fn ref_impl_solve_general_f<'b, T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    b: TensorReference<'b, T, DeviceCuda, Ix2>,
) -> Result<TensorMutable<'b, T, DeviceCuda, Ix2>>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
    let (_lu, _piv, x) = GESV::default().a(a).b(b).build()?.run()?;
    Ok(x.clone_to_mut())
}

/* #endregion */

/* #region solve_symmetric */

/// Solve one symmetric/Hermitian `a x = b` slice (the twin of the CPU
/// `ref_impl_solve_symmetric_f`): the `SYSV`/`HESV` pair is the builder's
/// choice, and the default triangle follows the device order.
pub fn ref_impl_solve_symmetric_f<'b, T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    b: TensorReference<'b, T, DeviceCuda, Ix2>,
    hermi: bool,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'b, T, DeviceCuda, Ix2>>
where
    T: CudaBlasFloat + CusolverSytrfScalar,
{
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
    let uplo = uplo.unwrap_or_else(|| match device.default_order() {
        RowMajor => Lower,
        ColMajor => Upper,
    });
    let (_udut, _piv, x) = match hermi {
        false => SYSV::<_, false>::default().a(a.view()).b(b).uplo(uplo).build()?.run()?,
        true => SYSV::<_, true>::default().a(a.view()).b(b).uplo(uplo).build()?.run()?,
    };
    Ok(x.clone_to_mut())
}

/* #endregion */

/* #region qr */

/// Generate `Q` in place from the `GEQRF` output: the `k` reflectors in `tau`
/// give the first `k` columns; further columns of `a` are an orthonormal
/// completion (the twin of the CPU `orgqr_2d`).
fn orgqr_2d<'a, 'tau, T>(
    a: TensorReference<'a, T, DeviceCuda, Ix2>,
    tau: TensorView<'tau, T, DeviceCuda, Ix1>,
    k: usize,
) -> Result<TensorMutable2<'a, T, DeviceCuda>>
where
    T: CudaBlasFloat + CusolverOrgqrScalar,
{
    ORGQR::default().a(a).tau(tau).k(k).build()?.run()
}

/// QR factorization of a single 2-D matrix (no parallel-mode handling), the
/// twin of the CPU `ref_impl_qr_simple_f`. `R` is copied out before `Q` is
/// generated: with `k = min(M, N)`, `Q` is `(M, K)`/`R` is `(K, N)` for
/// [`QrMode::Reduced`], and `(M, M)`/`(M, N)` for [`QrMode::Complete`].
#[allow(clippy::type_complexity)]
pub fn ref_impl_qr_simple_f<T>(
    a: TensorReference<'_, T, DeviceCuda, Ix2>,
    mode: QrMode,
) -> Result<(Tensor<T, DeviceCuda, Ix2>, Tensor<T, DeviceCuda, Ix2>)>
where
    T: CudaBlasFloat + CusolverOrgqrScalar,
{
    let device = a.device().clone();
    let [m, n] = *a.shape();
    let k = Ord::min(m, n);
    let (q_cols, r_rows) = match mode {
        QrMode::Reduced => (k, k),
        QrMode::Complete => (m, m),
        // the enum is `#[non_exhaustive]`: the CPU entry refuses a new mode
        _ => rstsr_invalid!(mode)?,
    };

    // zero-size: Q is the identity completion when only columns are missing
    if k == 0 {
        let q = if q_cols == 0 { zeros_f(([m, 0], &device))? } else { eye_f((m, &device))? }.into_dim::<Ix2>();
        let r = zeros_f(([r_rows, n], &device))?.into_dim::<Ix2>();
        return Ok((q, r));
    }

    let (mut h, tau) = GEQRF::default().a(a).build()?.run()?;
    // R: upper triangle of the first k rows (zero rows below for complete mode)
    let mut r: Tensor<T, DeviceCuda, Ix2> = zeros_f(([r_rows, n], &device))?.into_dim::<Ix2>();
    for i in 0..k {
        r.i_mut((i, i..n)).assign_f(h.view().i((i, i..n)))?;
    }

    // Q: in place on h when it already has q_cols columns; otherwise a
    // fresh buffer holding the leading columns of h (zero-padded completion)
    let q: Tensor<T, DeviceCuda, Ix2> = if q_cols == n {
        orgqr_2d(h.view_mut().into(), tau.view(), q_cols)?.into_owned().into_dim::<Ix2>()
    } else if q_cols < n {
        orgqr_2d(h.view().i((.., 0..q_cols)).into_dim::<Ix2>().into(), tau.view(), q_cols)?
            .into_owned()
            .into_dim::<Ix2>()
    } else {
        // complete mode, m > n: only k reflectors exist; the extra columns
        // are the orthonormal completion generated by ORGQR
        let mut q: Tensor<T, DeviceCuda, Ix2> = zeros_f(([m, q_cols], &device))?.into_dim::<Ix2>();
        q.i_mut((.., 0..n)).assign_f(h.view())?;
        orgqr_2d(q.view_mut().into(), tau.view(), k)?;
        q
    };
    Ok((q, r))
}

/* #endregion */

/* #region svd */

/// Single-slice GESVD behind the entries (the twin of the CPU
/// `ref_impl_svd_simple_f`): the CPU thread-pool pin has no counterpart, and
/// `gesdd` has no device-solver counterpart — asking for it is the declared
/// absence, not a silent fallback to `gesvd`.
#[allow(clippy::type_complexity)]
pub fn ref_impl_svd_simple_f<'a, T>(
    svd_args: SVDArgs_<'a, DeviceCuda, T>,
) -> Result<(Option<Tensor<T, DeviceCuda, Ix2>>, Tensor<T::Real, DeviceCuda, Ix1>, Option<Tensor<T, DeviceCuda, Ix2>>)>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let SVDArgs_ { a, full_matrices, driver } = svd_args;
    let (full_matrices, compute_uv) = match full_matrices {
        Some(true) => (true, true),
        Some(false) => (false, true),
        None => (false, false),
    };

    let driver = driver.unwrap_or("gesvd");
    match driver {
        "gesvd" => {
            let (s, u, vt, _) =
                GESVD::default().a(a.view()).full_matrices(full_matrices).compute_uv(compute_uv).build()?.run()?;
            Ok((u, s, vt))
        },
        "gesdd" => rstsr_raise!(
            UnImplemented,
            "{} has no divide-and-conquer `gesdd`; ask for `gesvd`",
            crate::backend::SOLVER
        )?,
        _ => rstsr_invalid!(driver)?,
    }
}

/// Single-slice Moore-Penrose pseudoinverse (the twin of the CPU
/// `ref_impl_pinv_f`): the CPU thread-pool pin has no counterpart, the rank
/// count reads the singular values from the host (a data-dependent count;
/// the device has no bool reduce), and the product is the device matmul entry
/// rather than the CPU's `GEMM` builder.
pub fn ref_impl_pinv_f<T>(
    a: TensorView<T, DeviceCuda, Ix2>,
    atol: Option<T::Real>,
    rtol: Option<T::Real>,
) -> Result<PinvResult<Tensor<T, DeviceCuda, Ix2>>>
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: FromPrimitive + CudaArith,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    // compute rcond value
    let atol = atol.unwrap_or(T::Real::zero());
    let rtol = rtol.unwrap_or({
        let [m, n] = *a.shape();
        let mnmax = T::Real::from_usize(m.max(n)).unwrap();
        mnmax * T::Real::epsilon()
    });
    let a_ref: TensorReference<'_, T, DeviceCuda, Ix2> = a.into();
    if let (s, Some(u), Some(vt), _) = GESVD_Builder::<T>::default().a(a_ref).full_matrices(false).build()?.run()? {
        // the rank count and the scale are a data-dependent host fold: the
        // device has no bool reduce, and both read the same singular values
        let s_host: Vec<T::Real> = crate::transfer::d2h_full(s.view().raw())?;
        let maxs = s_host.iter().copied().fold(T::Real::neg_infinity(), T::Real::max);
        let val = atol + rtol * maxs;
        let rank = s_host.iter().take_while(|&&x| x > val).count();

        let u_scaled: Tensor<T, DeviceCuda, IxD> = u.view().i((.., ..rank)) / s.view().i((None, ..rank));
        let a_pinv: Tensor<T, DeviceCuda, IxD> =
            matmul_f(vt.view().i((..rank, ..)).into_reverse_axes(), u_scaled.view().t())?;
        let pinv: Tensor<T, DeviceCuda, Ix2> = a_pinv.into_dim::<Ix2>().conj();
        Ok(PinvResult { pinv, rank })
    } else {
        unreachable!()
    }
}

/* #endregion */

/* #region lstsq */

/// Reference LAPACK `DLALSD` clamp: degenerate cutoffs (`<= 0` or `>= 1`) use eps.
fn lstsq_rcond_effective<R: num::Float>(rcond: R) -> R {
    if rcond <= R::zero() || rcond >= R::one() {
        R::epsilon()
    } else {
        rcond
    }
}

/// Strict descending-prefix rank from GESVD's singular values.
///
/// `None` means the `S` contract is violated (non-finite, negative or increasing)
/// or `rcond` is NaN; the caller maps it to the safe NaN result or the checked error.
fn lstsq_rank_from_s<R: num::Float>(s: &[R], rcond: R) -> Option<usize> {
    if rcond.is_nan() {
        return None;
    }
    if s.is_empty() {
        return Some(0);
    }
    if s.iter().any(|v| !v.is_finite() || *v < R::zero()) {
        return None;
    }
    if s.windows(2).any(|w| w[0] < w[1]) {
        return None;
    }
    let cutoff = lstsq_rcond_effective(rcond) * s[0];
    Some(s.iter().take_while(|v| **v > cutoff).count())
}

/// Column sums of `|x|^2` in `T::Real`, materializing an operand that is
/// contiguous in neither order before the device reduction.
fn lstsq_residual_sums<T>(
    x: TensorView<'_, T, DeviceCuda, Ix2>,
    device: &DeviceCuda,
) -> Result<Tensor<T::Real, DeviceCuda, Ix1>>
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
{
    // norm.rs precedent: the reduce kernel contracts one contiguous block
    let owned;
    let x = if x.layout().c_contig() || x.layout().f_contig() {
        x
    } else {
        owned = to_contig_f(&x, device.default_order())?.into_owned();
        owned.view()
    };
    let abs = abs_f(&x)?;
    let sq = mul_f(&abs, &abs)?;
    let sums = sum_with_args_f(&sq, (0, false))?;
    Ok(sums.into_dim::<Ix1>())
}

/// Single-slice least squares composed from thin GESVD and the device matmul:
/// `z = U^H b`, `x = V_r (z_r / s_r)`, and the projection residual
/// `b - U_n z_raw[..n]` for a tall full-rank slice.
///
/// A twin of the CPU flow except for the declared device differences: GESVD is
/// called directly from the `TensorReference` (mutable `a` stays mutable), the
/// rank fold reads `S` on the host, and the residual is the projection residual.
/// `s` is returned unchanged; an invalid `S` gives NaN `x`, rank 0 and no
/// residual by default, and raises under `linalg_check_info`.
///
/// Crate-internal: the `ReduceAcc` bound names the kernel's accumulator trait.
#[allow(clippy::type_complexity)]
pub(crate) fn ref_impl_lstsq_f<'a, T>(
    lstsq_args: GELSD_<'a, DeviceCuda, T>,
) -> Result<(
    Tensor<T, DeviceCuda, Ix2>,
    Tensor<T::Real, DeviceCuda, Ix1>,
    usize,
    Option<Tensor<T::Real, DeviceCuda, Ix1>>,
)>
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: FromPrimitive + CudaBlasFloat + ReduceAcc + num::Float,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let GELSD_ { a, b, rcond } = lstsq_args;
    let device = a.device().clone();
    let [m, n] = *a.shape();
    let [b_rows, k] = *b.shape();
    rstsr_assert_eq!(
        b_rows,
        m,
        InvalidLayout,
        "lstsq: b must have the same number of rows as a, got {} vs {m}",
        b_rows
    )?;
    if num::Float::is_nan(rcond) {
        return Err(rstsr_error!(InvalidValue, "lstsq: rcond must not be NaN"));
    }

    // zero-size: synthesize without GESVD, matching the CPU GELSD builder
    if m == 0 || n == 0 {
        let x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, k], &device))?.into_dim::<Ix2>();
        let s: Tensor<T::Real, DeviceCuda, Ix1> = zeros_f(([0], &device))?.into_dim::<Ix1>();
        let residuals = if n == 0 && m > 0 {
            if k == 0 {
                Some(zeros_f(([0], &device))?.into_dim::<Ix1>())
            } else {
                Some(lstsq_residual_sums(b.view(), &device)?)
            }
        } else {
            None
        };
        return Ok((x, s, 0, residuals));
    }

    // direct thin GESVD from the TensorReference: a tall in-order mutable `a`
    // is consumed in place; the wide path copies to scratch and leaves `a`
    let (s, u, vt, _superb) = GESVD::default().a(a).full_matrices(false).compute_uv(true).build()?.run()?;
    let u = u.expect("thin GESVD must return U");
    let vt = vt.expect("thin GESVD must return VT");

    // one host read of S: rank fold and S contract validation
    let s_host: Vec<T::Real> = crate::transfer::d2h_full(s.view().raw())?;
    let rank = match lstsq_rank_from_s(&s_host, rcond) {
        Some(rank) => rank,
        None => {
            if device.flags().linalg_check_info {
                rstsr_raise!(
                    InvalidValue,
                    "{} linalg: Lapack GESVD returned invalid singular values at slice {} (info = 0)",
                    crate::backend::BACKEND_LOWER,
                    crate::linalg::poison::slice_index()
                )?;
            }
            // default: safe NaN, no new poison record
            let mut x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, k], &device))?.into_dim::<Ix2>();
            if n * k > 0 {
                let nan_t: T = <T as num::NumCast>::from(f64::NAN)
                    .ok_or_else(|| rstsr_error!(InvalidValue, "lstsq: cannot represent NaN"))?;
                x.fill_f(nan_t)?;
            }
            return Ok((x, s, 0, None));
        },
    };

    if k == 0 {
        let x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, 0], &device))?.into_dim::<Ix2>();
        let residuals = if m > n && rank == n { Some(zeros_f(([0], &device))?.into_dim::<Ix1>()) } else { None };
        return Ok((x, s, rank, residuals));
    }
    if rank == 0 {
        let x: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, k], &device))?.into_dim::<Ix2>();
        return Ok((x, s, rank, None));
    }

    // z_raw = U^H b; z_scaled = z_raw[:rank] / s[:rank]; x = V_r z_scaled
    let z_raw = matmul_f(u.view().into_reverse_axes().conj(), b.view())?;
    let z_scaled = z_raw.view().i((..rank, ..)) / s.view().i((..rank, None));
    let x = matmul_f(vt.view().i((..rank, ..)).into_reverse_axes().conj(), z_scaled)?.into_dim::<Ix2>();

    // the projection residual uses the unscaled projection z_raw, not z_scaled
    let residuals = if m > n && rank == n {
        let u_view = u.view();
        let un = u_view.i((.., ..rank));
        let r = b.view() - matmul_f(un, z_raw.view().i((..rank, ..)))?;
        Some(lstsq_residual_sums(r.view().into_dim::<Ix2>(), &device)?)
    } else {
        None
    };
    Ok((x, s, rank, residuals))
}

/* #endregion */

#[cfg(test)]
mod tests {
    use super::{lstsq_rank_from_s, lstsq_rcond_effective};

    /// Reference LAPACK `DLALSD` clamp: `<= 0` and `>= 1` both become eps,
    /// while the largest value below 1 is kept and `±inf`/`-0.0` clamp.
    #[test]
    fn lstsq_rcond_clamps_degenerate_cutoffs() {
        assert_eq!(lstsq_rcond_effective(0.0_f64), f64::EPSILON);
        assert_eq!(lstsq_rcond_effective(-0.0_f64), f64::EPSILON);
        assert_eq!(lstsq_rcond_effective(-1.0_f64), f64::EPSILON);
        assert_eq!(lstsq_rcond_effective(1.0_f64), f64::EPSILON);
        assert_eq!(lstsq_rcond_effective(2.0_f64), f64::EPSILON);
        assert_eq!(lstsq_rcond_effective(f64::INFINITY), f64::EPSILON);
        assert_eq!(lstsq_rcond_effective(f64::NEG_INFINITY), f64::EPSILON);
        let below_one_f64 = f64::from_bits(1.0_f64.to_bits() - 1);
        assert!(below_one_f64 < 1.0 && below_one_f64 > 0.0);
        assert_eq!(lstsq_rcond_effective(below_one_f64), below_one_f64);
        assert_eq!(lstsq_rcond_effective(0.25_f64), 0.25);
        assert_eq!(lstsq_rcond_effective(0.0_f32), f32::EPSILON);
        assert_eq!(lstsq_rcond_effective(-0.0_f32), f32::EPSILON);
        assert_eq!(lstsq_rcond_effective(1.0_f32), f32::EPSILON);
        assert_eq!(lstsq_rcond_effective(f32::INFINITY), f32::EPSILON);
        assert_eq!(lstsq_rcond_effective(f32::NEG_INFINITY), f32::EPSILON);
        let below_one_f32 = f32::from_bits(1.0_f32.to_bits() - 1);
        assert!(below_one_f32 < 1.0 && below_one_f32 > 0.0);
        assert_eq!(lstsq_rcond_effective(below_one_f32), below_one_f32);
        assert_eq!(lstsq_rcond_effective(1e-3_f32), 1e-3);
    }

    /// The rank is the strict descending prefix and each exact graded boundary
    /// (`rcond = s_i / s_0`) excludes that singular value.
    #[test]
    fn lstsq_rank_is_the_strict_descending_prefix() {
        let s = [1.0_f64, 0.5, 0.25, 0.1, 1e-4];
        assert_eq!(lstsq_rank_from_s(&s, 1e-2), Some(4));
        assert_eq!(lstsq_rank_from_s(&[1.0, 0.5, 0.25, 0.1], 0.1), Some(3));
        assert_eq!(lstsq_rank_from_s(&s, 1e-4), Some(4));
        assert_eq!(lstsq_rank_from_s(&s, 1e-5), Some(5));
        let graded = [1.0_f64, 0.1, 0.01, 0.001, 0.0001];
        assert_eq!(lstsq_rank_from_s(&graded, 0.1), Some(1));
        assert_eq!(lstsq_rank_from_s(&graded, 0.01), Some(2));
        assert_eq!(lstsq_rank_from_s(&graded, 0.001), Some(3));
        assert_eq!(lstsq_rank_from_s(&graded, 0.0001), Some(4));
        assert_eq!(lstsq_rank_from_s(&graded, 1e-5), Some(5));
        let below_one_f64 = f64::from_bits(1.0_f64.to_bits() - 1);
        assert_eq!(lstsq_rank_from_s(&graded, below_one_f64), Some(1));
        let below_one_f32 = f32::from_bits(1.0_f32.to_bits() - 1);
        assert_eq!(lstsq_rank_from_s(&[1.0_f32, 0.5, 0.25], below_one_f32), Some(1));
        assert_eq!(lstsq_rank_from_s::<f64>(&[], 1e-10), Some(0));
        // equal values are non-increasing and count
        assert_eq!(lstsq_rank_from_s(&[2.0_f32, 2.0, 2.0], 0.5), Some(3));
    }

    /// Degenerate cutoffs clamp to eps; the strict prefix then counts the band above eps.
    #[test]
    fn lstsq_rank_clamps_degenerate_cutoffs() {
        let s = [1.0_f64, 0.5, 1e-8, 1e-18];
        for rcond in [0.0, -1.0, 1.0, 2.0] {
            assert_eq!(lstsq_rank_from_s(&s, rcond), Some(3), "rcond {rcond}");
        }
        let s32 = [1.0_f32, 0.5, 1e-8, 1e-10];
        for rcond in [0.0_f32, -1.0, 1.0, 2.0] {
            assert_eq!(lstsq_rank_from_s(&s32, rcond), Some(2), "rcond {rcond}");
        }
    }

    /// An invalid `S` or NaN `rcond` yields `None` (the safe-NaN / checked error path).
    #[test]
    fn lstsq_rank_rejects_invalid_s_and_rcond() {
        assert_eq!(lstsq_rank_from_s(&[1.0_f64, f64::NAN], 1e-10), None);
        assert_eq!(lstsq_rank_from_s(&[f64::INFINITY, 1.0], 1e-10), None);
        assert_eq!(lstsq_rank_from_s(&[1.0_f64, -0.5], 1e-10), None);
        assert_eq!(lstsq_rank_from_s(&[0.5_f64, 1.0], 1e-10), None);
        assert_eq!(lstsq_rank_from_s(&[1.0_f64, 0.5], f64::NAN), None);
        assert_eq!(lstsq_rank_from_s(&[0.0_f64], 1e-10), Some(0));
    }

    /// A huge-dimension default `eps * max(m, n)` reaches 1 in f32/f64 and is clamped:
    /// without the clamp a naive `s > 1.0 * s_max` prefix would be empty.
    #[test]
    fn lstsq_rank_default_cutoff_above_one_is_clamped() {
        let default_f32 = f32::EPSILON * 8_388_609usize as f32;
        assert_eq!(default_f32, 1.0 + f32::EPSILON);
        assert_eq!(lstsq_rank_from_s(&[1.0_f32, 0.5], default_f32), Some(2));
        let default_f64 = f64::EPSILON * 9_007_199_254_740_993usize as f64;
        assert_eq!(default_f64, 2.0);
        assert_eq!(lstsq_rank_from_s(&[1.0_f64, 0.5], default_f64), Some(2));
    }

    /// The discriminating 8x5 spectrum: default `eps * max(m, n)` and explicit
    /// `eps` give different ranks from the measured/ideal singular values.
    #[test]
    fn lstsq_default_cutoff_discriminates_from_eps() {
        let scales_f64 = [1.0, 4.0 * f64::EPSILON, 0.25 * f64::EPSILON, 0.05 * f64::EPSILON, 0.01 * f64::EPSILON];
        let default_f64 = f64::EPSILON * 8.0;
        assert!(scales_f64[0] > default_f64);
        assert!(scales_f64[1] < default_f64 && scales_f64[1] > f64::EPSILON);
        assert!(scales_f64[2] < f64::EPSILON);
        assert_eq!(lstsq_rank_from_s(&scales_f64, default_f64), Some(1));
        assert_eq!(lstsq_rank_from_s(&scales_f64, f64::EPSILON), Some(2));

        let scales_f32 = [1.0_f32, 4.0 * f32::EPSILON, 0.25 * f32::EPSILON, 0.05 * f32::EPSILON, 0.01 * f32::EPSILON];
        let default_f32 = f32::EPSILON * 8.0;
        assert!(scales_f32[1] < default_f32 && scales_f32[1] > f32::EPSILON);
        assert!(scales_f32[2] < f32::EPSILON);
        assert_eq!(lstsq_rank_from_s(&scales_f32, default_f32), Some(1));
        assert_eq!(lstsq_rank_from_s(&scales_f32, f32::EPSILON), Some(2));
    }
}
