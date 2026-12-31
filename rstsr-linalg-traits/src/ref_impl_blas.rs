//! Reference implementations of linalg families over a LAPACK-driver device.
//!
//! Most families are implemented here once against the `LapackDriverAPI` bounds
//! of `rstsr-blas-traits` and reused by the CPU BLAS device crates, which only
//! supply the driver. The entries are the device-facing `ref_impl_*_f`
//! functions and the shared helpers they compose; the device crates wrap them in
//! the dispatch-trait impls, and callers never reach this module through the
//! user-facing prelude.

use crate::stack::{stack_shape, stack_slice_at, stack_slice_at_mut, StackLayout};
use crate::traits_def::{EigSide, EighArgs_, MatrixFunctionResult, PinvResult, QrMode, SVDArgs_};
use num::{Complex, Float, FromPrimitive, One, Zero};
use rstsr_blas_traits::lapack_solve::GESV;
use rstsr_blas_traits::prelude::*;
use rstsr_blas_traits::threading::get_blas_thread_pin;
use rstsr_blas_traits::util::util_layout::get_output_order;
use rstsr_core::prelude::rt;
use rstsr_core::prelude_dev::*;

/// BLAS team size for a reference-impl task: an explicit outer
/// `with_blas_num_threads` pin on the calling thread wins; otherwise the device
/// rayon pool width outside workers and `1` inside a rayon worker (so parallel
/// rayon loops do not multiply BLAS teams across workers).
pub fn ref_blas_num_threads(device: &impl DeviceRayonAPI) -> usize {
    get_blas_thread_pin().unwrap_or_else(|| device.get_current_pool().map_or(1, |pool| pool.current_num_threads()))
}
/* #region cholesky */

pub fn ref_impl_cholesky_f<T, B>(
    a: TensorReference<T, B, Ix2>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let uplo = uplo.unwrap_or_else(|| match device.default_order() {
        RowMajor => Lower,
        ColMajor => Upper,
    });
    let task = || POTRF::default().a(a).uplo(uplo).build()?.run();
    let mut result = device.with_blas_num_threads(nthreads, task)?;
    match uplo {
        Upper => triu(result.view_mut()),
        Lower => tril(result.view_mut()),
    };
    Ok(result.clone_to_mut())
}

/* #endregion */

/* #region cho_factor */

/// Factor from the Cholesky decomposition of one slice: the `uplo` triangle
/// of `a` is overwritten with the factor in place when `a` is mutable and
/// c- or f-prefer (either storage order), or in a contiguous work buffer
/// written back into `a` when `a` is strided; an immutable `a` is factored
/// into a fresh buffer. With `clean`, the other triangle is zeroed.
pub fn ref_impl_cho_factor_f<T, B>(
    a: TensorReference<T, B, Ix2>,
    uplo: FlagUpLo,
    clean: bool,
) -> Result<TensorMutable<T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let task = || POTRF::default().a(a).uplo(uplo).build()?.run();
    let mut result = device.with_blas_num_threads(nthreads, task)?;
    if clean {
        match uplo {
            Upper => triu(result.view_mut()),
            Lower => tril(result.view_mut()),
        };
    }
    Ok(result.clone_to_mut())
}

/// Solve from the Cholesky factors of one slice: the `uplo` triangle of `c`
/// holds the factor (one triangle is read, the rest may hold anything), `b`
/// the `(N, K)` right-hand side — overwritten in place when mutable and in
/// either storage order (c- or f-prefer), or in a contiguous work buffer
/// written back into `b` when strided.
/// Two triangular solves per slice: `Lower` reads `L z = b`, `Lᴴ x = z`;
/// `Upper` reads `Uᴴ z = b`, `U x = z`.
pub fn ref_impl_cho_solve_f<'b, T, B>(
    c: TensorView<'_, T, B, Ix2>,
    uplo: FlagUpLo,
    b: TensorReference<'b, T, B, Ix2>,
) -> Result<TensorMutable<'b, T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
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
    let mut y = overwritable_convert(b)?;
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

pub fn ref_impl_eigh_simple_f<'a, B, T>(
    eigh_args: EighArgs_<'a, '_, B, T>,
) -> Result<(Tensor<T::Real, B, Ix1>, Option<TensorMutable<'a, T, B, Ix2>>)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let EighArgs_ { a, b, uplo, eigvals_only, eig_type, subset_by_index, subset_by_value, driver } = eigh_args;
    // the builder accepts a subset, but no driver computes one: refuse it rather than discard it
    rstsr_assert!(
        subset_by_index.is_none() && subset_by_value.is_none(),
        UnImplemented,
        "eigh: `subset_by_index` and `subset_by_value` are not implemented"
    )?;
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);

    let jobz = if eigvals_only { 'N' } else { 'V' };
    if b.is_some() {
        let driver = driver.unwrap_or("gvd");
        let (w, v) = match driver {
            "gv" => {
                let task = || SYGV::default().a(a).b(b.unwrap()).jobz(jobz).itype(eig_type).uplo(uplo).build()?.run();
                device.with_blas_num_threads(nthreads, task)?
            },
            "gvd" => {
                let task = || SYGVD::default().a(a).b(b.unwrap()).jobz(jobz).itype(eig_type).uplo(uplo).build()?.run();
                device.with_blas_num_threads(nthreads, task)?
            },
            _ => rstsr_invalid!(driver)?,
        };
        match eigvals_only {
            true => Ok((w, None)),
            false => Ok((w, Some(v.clone_to_mut()))),
        }
    } else {
        let driver = driver.unwrap_or("evd");
        let (w, v) = match driver {
            "ev" => {
                let task = || SYEV::default().a(a).jobz(jobz).uplo(uplo).build()?.run();
                device.with_blas_num_threads(nthreads, task)?
            },
            "evd" => {
                let task = || SYEVD::default().a(a).jobz(jobz).uplo(uplo).build()?.run();
                device.with_blas_num_threads(nthreads, task)?
            },
            _ => rstsr_invalid!(driver)?,
        };
        match eigvals_only {
            true => Ok((w, None)),
            false => Ok((w, Some(v.clone_to_mut()))),
        }
    }
}

/* #endregion */

/* #region eig */

/// Eigenvalues (and the requested eigenvector blocks) of one 2-D matrix; the
/// input is consumed as scratch (overwritten by `GEEV` where the backend
/// writes it back).
pub fn ref_impl_eig_simple_f<T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    left: bool,
    right: bool,
) -> Result<(
    Tensor<Complex<T::Real>, B, Ix1>,
    Option<Tensor<Complex<T::Real>, B, Ix2>>,
    Option<Tensor<Complex<T::Real>, B, Ix2>>,
)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    device.with_blas_num_threads(nthreads, || GEEV::default().a(a).left(left).right(right).build()?.run())
}

/// Rescale every column of `v` to unit 2-norm (SciPy's convention for `GGEV`;
/// LAPACK scales the largest component to `abs(re) + abs(im) = 1`).
fn normalize_eigvec_columns<R, B>(mut v: Tensor<Complex<R>, B, Ix2>) -> Tensor<Complex<R>, B, Ix2>
where
    R: Float,
    B: DeviceAPI<Complex<R>, Raw = Vec<Complex<R>>>,
{
    let (m, n) = (v.nrow(), v.ncol());
    let offset = v.offset();
    let (rs, cs) = (v.stride()[0], v.stride()[1]);
    let raw = v.raw_mut();
    for j in 0..n {
        let col = |i: usize| (offset as isize + i as isize * rs + j as isize * cs) as usize;
        let norm_sq = (0..m).map(|i| raw[col(i)].norm_sqr()).fold(R::zero(), |acc, x| acc + x);
        let norm = norm_sq.sqrt();
        for i in 0..m {
            raw[col(i)] = raw[col(i)] / norm;
        }
    }
    v
}

/// Generalized eigenvalues of `A v = lambda B v` (and the requested
/// eigenvector blocks) of one pair of 2-D matrices; both inputs are consumed
/// as scratch (destroyed by `GGEV`). Returns the raw `(alpha, beta)` pair
/// (`lambda = alpha / beta`, see [`write_generalized_eigenvalues`]) with the
/// eigenvectors rescaled to unit 2-norm.
pub fn ref_impl_eig_generalized_simple_f<'b, T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    b: TensorReference<'b, T, B, Ix2>,
    left: bool,
    right: bool,
) -> Result<(
    Tensor<Complex<T::Real>, B, Ix1>,
    Tensor<Complex<T::Real>, B, Ix1>,
    Option<Tensor<Complex<T::Real>, B, Ix2>>,
    Option<Tensor<Complex<T::Real>, B, Ix2>>,
)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let (alpha, beta, vl, vr) =
        device.with_blas_num_threads(nthreads, || GGEV::default().a(a).b(b).left(left).right(right).build()?.run())?;
    let vl = vl.map(normalize_eigvec_columns);
    let vr = vr.map(normalize_eigvec_columns);
    // LAPACK's `beta` is real for a real routine and complex otherwise; the
    // composition passes it on as complex
    let beta: Tensor<Complex<T::Real>, B, Ix1> = rt::asarray((
        beta.raw().iter().map(|&x| Complex::new(x.re(), x.im())).collect::<Vec<_>>(),
        beta.shape().to_vec(),
        &device,
    ))
    .into_dim::<Ix1>();
    Ok((alpha, beta, vl, vr))
}

/// `a / b` in the overflow- and underflow-safe form (as NumPy divides):
/// `num`'s `|b|^2` factor loses the quotient as soon as `|b|` leaves about
/// `1e±154` for `f64` or `1e±19` for `f32`. A real `b` divides component-wise,
/// a complex one by Smith's algorithm.
fn cdiv<R: Float>(a: Complex<R>, b: Complex<R>) -> Complex<R> {
    if b.im.is_zero() {
        Complex::new(a.re / b.re, a.im / b.re)
    } else if b.re.abs() >= b.im.abs() {
        let r = b.im / b.re;
        let d = b.re + r * b.im;
        Complex::new((a.re + a.im * r) / d, (a.im - a.re * r) / d)
    } else {
        let r = b.re / b.im;
        let d = b.im + r * b.re;
        Complex::new((a.re * r + a.im) / d, (a.im * r - a.re) / d)
    }
}

/// Write `w = alpha / beta` into `w` with SciPy's rules for a vanishing
/// `beta`: `alpha != 0` gives (projective) infinity, `alpha = beta = 0` gives
/// `nan` (`nan + 0j` when every `alpha` is real, `nan + nan j` otherwise;
/// decided for this slice — SciPy decides over the whole stack). The quotient
/// is taken in an overflow- and underflow-safe form.
pub fn write_generalized_eigenvalues<R, B>(
    alpha: &[Complex<R>],
    beta: &[Complex<R>],
    w: &mut TensorMut<'_, Complex<R>, B, Ix1>,
) -> Result<()>
where
    R: Float,
    B: DeviceAPI<Complex<R>, Raw = Vec<Complex<R>>>,
{
    assert_eq!(w.shape(), &[alpha.len()]);
    assert_eq!(alpha.len(), beta.len());
    let all_real = alpha.iter().all(|a| a.im == R::zero());
    let offsets: Vec<usize> = IterLayout::new(w.layout(), TensorIterOrder::C)?.collect();
    let raw = w.raw_mut();
    for (k, off) in offsets.into_iter().enumerate() {
        let (a, b) = (alpha[k], beta[k]);
        raw[off] = if b != Complex::<R>::zero() {
            cdiv(a, b)
        } else if a != Complex::<R>::zero() {
            Complex::<R>::new(R::infinity(), R::zero())
        } else if all_real {
            Complex::<R>::new(R::nan(), R::zero())
        } else {
            Complex::<R>::new(R::nan(), R::nan())
        };
    }
    Ok(())
}

/// Write row `r` of a `(..., 2, n)` homogeneous spectrum slice, element `k`
/// taking `f(k)`.
fn write_spectrum_row<R, B>(dst: &mut TensorMut<'_, Complex<R>, B, Ix2>, r: usize, f: impl FnMut(usize) -> Complex<R>)
where
    R: Float,
    B: DeviceAPI<Complex<R>, Raw = Vec<Complex<R>>>,
{
    let layout = dst.layout().clone();
    let n = layout.shape()[1];
    let base = layout.offset() as isize + r as isize * layout.stride()[0];
    let cs = layout.stride()[1];
    let raw = dst.raw_mut();
    let mut f = f;
    for k in 0..n {
        raw[(base + k as isize * cs) as usize] = f(k);
    }
}

/// Allocate the zero-filled `eig` outputs for a stack of `n x n` matrices:
/// the spectrum `(..., n)` or the homogeneous `(..., 2, n)` stack, and the
/// requested eigenvector blocks `(..., n, n)`.
#[allow(clippy::type_complexity)]
fn eig_outputs<T, B>(
    batch_shape: &[usize],
    n: usize,
    left: bool,
    right: bool,
    homogeneous: bool,
    order: FlagOrder,
    device: &B,
) -> Result<(
    Tensor<Complex<T::Real>, B, IxD>,
    Option<Tensor<Complex<T::Real>, B, IxD>>,
    Option<Tensor<Complex<T::Real>, B, IxD>>,
)>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T>,
{
    let w_inner = if homogeneous { vec![2, n] } else { vec![n] };
    let w = zeros_f((stack_shape(batch_shape, &w_inner, order), device))?;
    let block = || zeros_f((stack_shape(batch_shape, &[n, n], order), device));
    let vl = if left { Some(block()?) } else { None };
    let vr = if right { Some(block()?) } else { None };
    Ok((w, vl, vr))
}

/// The static-dim `eig`/`eigvals` overloads type the result by `a`: a `b`
/// with more batch axes than `a` has no static result rank and is rejected
/// there (`static_ndim_a` is `Some`), while the dynamic-dim overloads
/// broadcast instead (`static_ndim_a` is `None`).
pub fn check_static_generalized_ranks(
    ndim_a: usize,
    ndim_b: usize,
    static_ndim_a: Option<usize>,
    entry: &str,
) -> Result<()> {
    rstsr_assert!(
        static_ndim_a.is_none() || ndim_a >= ndim_b,
        InvalidLayout,
        "{entry}: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is {ndim_a}-D, b is {ndim_b}-D); use dynamic dims"
    )
}

/// n-dim `eig`: the eigenvalues and the requested eigenvector blocks of every
/// square matrix slice of the stack (the two matrix axes are the last two
/// shape axes under a row-major device, the first two under a column-major
/// one; the rest is the batch). With a second matrix `b` the problem is the
/// generalized `A v = lambda B v`, and the batch dims of `a` and `b` broadcast
/// against each other (aligned from the left under a column-major device).
///
/// `left`/`right` select the eigenvector blocks; `homogeneous` gives the
/// `(alpha, beta)` spectrum stacked on the second-to-last axis `(..., 2, n)`
/// (`beta` identically one for the standard problem) instead of the
/// eigenvalues `(..., n)` (the quotient is taken in an overflow- and
/// underflow-safe form; see [`write_generalized_eigenvalues`]).
///
/// The inputs are consumed by the call: an in-order mutable input is destroyed
/// by the per-slice driver call when its batch needs no broadcast, and nothing
/// is written back; a read-only or owned input reaches the driver as a view
/// and is copied into the call order. `entry` names the calling entry (`"eig"`
/// or `"eigvals"`) in the error messages.
#[allow(clippy::type_complexity)]
pub fn ref_impl_eig_nd_f<T, B>(
    a: TensorReference<'_, T, B, IxD>,
    b: Option<TensorReference<'_, T, B, IxD>>,
    side: EigSide,
    homogeneous: bool,
    entry: &str,
) -> Result<(
    Tensor<Complex<T::Real>, B, IxD>,
    Option<Tensor<Complex<T::Real>, B, IxD>>,
    Option<Tensor<Complex<T::Real>, B, IxD>>,
)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let (left, right) = (side.wants_left(), side.wants_right());
    let device = a.device().clone();
    let order = device.default_order();

    // the inputs go through `overwritable_convert` once
    let mut converted_a = overwritable_convert_with_order(a, order)?;
    let a_stack = StackLayout::new(converted_a.view().layout(), 2, order)?;
    let inner_a = a_stack.inner_shape();
    rstsr_assert_eq!(
        inner_a[0],
        inner_a[1],
        InvalidLayout,
        "{entry}: matrix a must be square, got {}x{}",
        inner_a[0],
        inner_a[1]
    )?;
    let mut converted_b = match b {
        Some(b) => {
            rstsr_assert!(device.same_device(b.device()), DeviceMismatch, "{entry}: a and b are on different devices")?;
            let converted_b = overwritable_convert_with_order(b, order)?;
            let inner_b = StackLayout::new(converted_b.view().layout(), 2, order)?.inner_shape().to_vec();
            rstsr_assert_eq!(
                inner_a,
                inner_b.as_slice(),
                InvalidLayout,
                "{entry}: a and b must share the matrix shape, got {:?} vs {:?}",
                inner_a,
                inner_b
            )?;
            Some(converted_b)
        },
        None => None,
    };
    let b_stack = converted_b.as_ref().map(|cb| StackLayout::new(cb.view().layout(), 2, order)).transpose()?;
    let batch_out = match &b_stack {
        Some(stack) => broadcast_shapes_f(&[a_stack.batch_shape().to_vec(), stack.batch_shape().to_vec()], order)?,
        None => a_stack.batch_shape().to_vec(),
    };
    let n = inner_a[0];
    let (mut w, mut vl, mut vr) = eig_outputs::<T, B>(&batch_out, n, left, right, homogeneous, order, &device)?;
    let n_batch = batch_out.iter().product::<usize>();
    // empty matrix or empty batch: zero-filled outputs, the drivers are not called
    if n == 0 || n_batch == 0 {
        return Ok((w, vl, vr));
    }
    let w_stack = StackLayout::new(w.layout(), if homogeneous { 2 } else { 1 }, order)?;
    let vl_stack = vl.as_ref().map(|v| StackLayout::new(v.layout(), 2, order)).transpose()?;
    let vr_stack = vr.as_ref().map(|v| StackLayout::new(v.layout(), 2, order)).transpose()?;

    // one batch element: the driver call and the output slices
    let mut kernel =
        |a: TensorReference<'_, T, B, Ix2>, b: Option<TensorReference<'_, T, B, Ix2>>, i: usize| -> Result<()> {
            let (alpha, beta, vl_i, vr_i) = match b {
                Some(b) => {
                    let (alpha, beta, vl_i, vr_i) = ref_impl_eig_generalized_simple_f(a, b, left, right)?;
                    (alpha, Some(beta), vl_i, vr_i)
                },
                None => {
                    let (w_i, vl_i, vr_i) = ref_impl_eig_simple_f(a, left, right)?;
                    (w_i, None, vl_i, vr_i)
                },
            };
            // spectrum: (alpha, beta) stack, or eigenvalues (beta = 1 for GEEV)
            match beta {
                Some(beta) if homogeneous => {
                    let mut w_slice = stack_slice_at_mut(w.view_mut(), &w_stack, i)?.into_dim::<Ix2>();
                    write_spectrum_row(&mut w_slice, 0, |k| alpha.raw()[k]);
                    write_spectrum_row(&mut w_slice, 1, |k| beta.raw()[k]);
                },
                Some(beta) => {
                    let mut w_slice = stack_slice_at_mut(w.view_mut(), &w_stack, i)?.into_dim::<Ix1>();
                    write_generalized_eigenvalues(alpha.raw(), beta.raw(), &mut w_slice)?;
                },
                None if homogeneous => {
                    let mut w_slice = stack_slice_at_mut(w.view_mut(), &w_stack, i)?.into_dim::<Ix2>();
                    write_spectrum_row(&mut w_slice, 0, |k| alpha.raw()[k]);
                    write_spectrum_row(&mut w_slice, 1, |_| Complex::one());
                },
                None => stack_slice_at_mut(w.view_mut(), &w_stack, i)?.into_dim::<Ix1>().assign_f(alpha)?,
            }
            if let (Some(vl), Some(vl_i)) = (vl.as_mut(), vl_i) {
                stack_slice_at_mut(vl.view_mut(), vl_stack.as_ref().unwrap(), i)?.into_dim::<Ix2>().assign_f(vl_i)?;
            }
            if let (Some(vr), Some(vr_i)) = (vr.as_mut(), vr_i) {
                stack_slice_at_mut(vr.view_mut(), vr_stack.as_ref().unwrap(), i)?.into_dim::<Ix2>().assign_f(vr_i)?;
            }
            Ok(())
        };

    // an input is destroyed in place only when each of its slices is used once
    // (its batch is the output batch); a slice of a broadcast input is copied
    // out of a view broadcast to the output batch
    let a_in_place = a_stack.batch_shape() == batch_out.as_slice();
    let b_in_place = b_stack.as_ref().is_none_or(|stack| stack.batch_shape() == batch_out.as_slice());
    let full = stack_shape(&batch_out, &[n, n], order);
    for i in 0..n_batch {
        // a slice copied out of a broadcast view lives in these bindings
        #[allow(unused_assignments)]
        let (mut a_copy, mut b_copy) = (None::<Tensor<T, B, Ix2>>, None);
        let a_slice: TensorReference<'_, T, B, Ix2> = if a_in_place {
            stack_slice_at_mut(converted_a.view_mut(), &a_stack, i)?.into_dim::<Ix2>().into()
        } else {
            let a_view = converted_a.view();
            let a_full = a_view.broadcast_to(full.clone());
            let a_full_stack = StackLayout::new(a_full.layout(), 2, order)?;
            a_copy = Some(stack_slice_at(a_full.view(), &a_full_stack, i)?.into_dim::<Ix2>().into_owned());
            a_copy.as_mut().unwrap().view_mut().into()
        };
        let b_slice: Option<TensorReference<'_, T, B, Ix2>> = match converted_b.as_mut() {
            Some(converted_b) => Some(if b_in_place {
                stack_slice_at_mut(converted_b.view_mut(), b_stack.as_ref().unwrap(), i)?.into_dim::<Ix2>().into()
            } else {
                let b_view = converted_b.view();
                let b_full = b_view.broadcast_to(full.clone());
                let b_full_stack = StackLayout::new(b_full.layout(), 2, order)?;
                b_copy = Some(stack_slice_at(b_full.view(), &b_full_stack, i)?.into_dim::<Ix2>().into_owned());
                b_copy.as_mut().unwrap().view_mut().into()
            }),
            None => None,
        };
        kernel(a_slice, b_slice, i)?;
    }
    Ok((w, vl, vr))
}

/* #endregion */

/* #region qr */

/// Generate `Q` in place from the `GEQRF` output: the `k` reflectors in `tau`
/// give the first `k` columns; further columns of `a` are an orthonormal
/// completion.
fn orgqr_2d<'a, 'tau, T, B>(
    a: TensorReference<'a, T, B, Ix2>,
    tau: TensorView<'tau, T, B, Ix1>,
    k: usize,
) -> Result<TensorMutable2<'a, T, B>>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T> + ORGQRDriverAPI<T>,
{
    ORGQR::default().a(a).tau(tau).k(k).build()?.run()
}

/// QR factorization of a single 2-D matrix (no parallel-mode handling).
///
/// The input is consumed as scratch (destroyed by `GEQRF`). `R` is copied out
/// before `Q` is generated; with `k = min(M, N)`, `Q` is `(M, K)`/`R` is
/// `(K, N)` for [`QrMode::Reduced`], and `(M, M)`/`(M, N)` for
/// [`QrMode::Complete`].
pub fn ref_impl_qr_simple_f<T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    mode: QrMode,
) -> Result<(Tensor<T, B, Ix2>, Tensor<T, B, Ix2>)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    device.with_blas_num_threads(nthreads, || {
        let [m, n] = *a.shape();
        let k = Ord::min(m, n);
        let (q_cols, r_rows) = match mode {
            QrMode::Reduced => (k, k),
            QrMode::Complete => (m, m),
        };

        // zero-size: Q is the identity completion when only columns are missing
        if k == 0 {
            let q = if q_cols == 0 { zeros_f(([m, 0], &device))? } else { eye_f((m, &device))? }.into_dim::<Ix2>();
            let r = zeros_f(([r_rows, n], &device))?.into_dim::<Ix2>();
            return Ok((q, r));
        }

        let (mut h, tau) = GEQRF::default().a(a).build()?.run()?;
        // R: upper triangle of the first k rows (zero rows below for complete mode)
        let mut r: Tensor<T, B, Ix2> = zeros_f(([r_rows, n], &device))?.into_dim::<Ix2>();
        for i in 0..k {
            r.i_mut((i, i..n)).assign_f(h.view().i((i, i..n)))?;
        }

        // Q: in place on h when it already has q_cols columns; otherwise a
        // fresh buffer holding the leading columns of h (zero-padded completion)
        let q: Tensor<T, B, Ix2> = if q_cols == n {
            orgqr_2d(h.view_mut().into(), tau.view(), q_cols)?.into_owned().into_dim::<Ix2>()
        } else if q_cols < n {
            orgqr_2d(h.view().i((.., 0..q_cols)).into_dim::<Ix2>().into(), tau.view(), q_cols)?
                .into_owned()
                .into_dim::<Ix2>()
        } else {
            // complete mode, m > n: only k reflectors exist; the extra columns
            // are the orthonormal completion generated by ORGQR
            let mut q: Tensor<T, B, Ix2> = zeros_f(([m, q_cols], &device))?.into_dim::<Ix2>();
            q.i_mut((.., 0..n)).assign_f(h.view())?;
            orgqr_2d(q.view_mut().into(), tau.view(), k)?;
            q
        };
        Ok((q, r))
    })
}

/* #endregion */

/* #region schur */

/// Schur decomposition of a single 2-D matrix: the Schur form `T` (in a fresh
/// tensor) and the Schur vectors `Z` (`A = Z T Zᴴ`); the input is consumed as
/// scratch (destroyed by `GEES`).
///
/// The spectrum stays in the builder's result and is discarded here: a 1x1
/// block of `T` holds its eigenvalue on the diagonal, and a 2x2 block of a
/// real form holds a complex-conjugate pair that is not on the diagonal of
/// that block.
pub fn ref_impl_schur_simple_f<T, B>(
    a: TensorReference<'_, T, B, Ix2>,
) -> Result<(Tensor<T, B, Ix2>, Tensor<T, B, Ix2>)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    device.with_blas_num_threads(nthreads, || -> Result<(Tensor<T, B, Ix2>, Tensor<T, B, Ix2>)> {
        let (t_buf, _w, vs) = GEES::default().a(a).build()?.run()?;
        let z: Tensor<T, B, Ix2> = match vs {
            Some(z) => z.into_owned(),
            None => rstsr_invalid!("schur: the Schur vectors are required")?,
        };
        let mut t: Tensor<T, B, Ix2> = zeros_f((*t_buf.view().shape(), &device))?.into_dim::<Ix2>();
        t.assign_f(t_buf.view())?;
        Ok((t, z))
    })
}

/* #endregion */

/* #region matfun */

/* The four matrix functions share this composition: the stack is converted
to the column-major call order once, each slice takes its Schur form
through the triangular shortcut or `?GEES`, the real-vs-complex
branch is decided per slice from the spectrum and applied to the batch as
a whole, the kernels of `rstsr_blas_traits::matfun` run on the
raw buffers, and the back transform `Z U Zᴴ` closes the slice. The
outputs are fresh. The real-input compositions are generic over the
real scalar (the complexified slices go through `Complex<R>`, which the
device drivers serve), the complex-input ones over the complex scalar. */

use rstsr_blas_traits::matfun as matfun_kernel;
use rstsr_blas_traits::matfun::is_complex_dtype;

/// Per-slice Schur preparation shared by the matrix functions.
pub(crate) struct SchurPrepF<T, B>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    /// The Schur form, an owned column-major `n x n` buffer.
    pub t: Tensor<T, B, Ix2>,
    /// The spectrum: the `?GEES` eigenvalues, or the closed forms on the
    /// diagonal and the standardized 2x2 blocks for the shortcut.
    pub w: Vec<Complex<T::Real>>,
    /// The Schur vectors when computed (`None` on the triangular shortcut).
    pub z: Option<Tensor<T, B, Ix2>>,
    /// Whether the form carries 2x2 blocks (always false for a complex form).
    pub has_2x2: bool,
    /// Whether the form is strictly upper triangular (no 2x2 block).
    /// Reported for the composition-level sanity assertions of the device
    /// tests (the shortcut skips the back transform).
    #[allow(dead_code)]
    pub strictly_tri: bool,
    /// Whether the slice took the triangular shortcut (`Z = None`).
    #[allow(dead_code)]
    pub shortcut: bool,
}

/// The Schur form of one slice: a dtype-generic wrapper over the real and
/// complex prepares (the shortcut checks the strict triangularity for a
/// complex form and the quasi-triangularity for a real one).
pub(crate) fn schur_prepare_f<T, B>(
    a: TensorView<'_, T, B, Ix2>,
    allow_quasi_shortcut: bool,
) -> Result<SchurPrepF<T, B>>
where
    T: BlasFloat,
    Complex<T::Real>: From<T>,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let n = a.shape()[0];
    let real_form = !is_complex_dtype::<T>();
    // every raw-buffer read below assumes a column-major buffer: make the
    // slice column-major first (one copy for a row-major slice; the `?GEES`
    // bridge would copy it anyway)
    let a_owned;
    let a_view = if a.f_prefer() {
        a
    } else {
        a_owned = a.to_contig_f(ColMajor)?.into_owned();
        a_owned.view()
    };
    let a = a_view;
    // the shortcut takes the buffer as its own Schur form for all four
    // entries: a strictly triangular input is its own Schur form with
    // `Z = I`, and a standardized real quasi-triangular one too (the
    // complex branch's rotations then accumulate into the identity
    // stand-in). A real-eigenvalue (non-standardized) 2x2 block still
    // takes `?GEES`.
    let shortcut = allow_quasi_shortcut
        && (matfun_kernel::is_schur_form(a.raw(), n, n) || matfun_kernel::is_upper_triangular(a.raw(), n, n));
    if shortcut {
        let mut t: Tensor<T, B, Ix2> = zeros_f(([n, n].f(), &device))?.into_dim::<Ix2>();
        t.assign_f(a)?;
        // the spectrum from the buffer: the diagonal entries, and the
        // closed form of every first-subdiagonal pair (the real form's 2x2
        // blocks; the complex closed form on the real entries gives the
        // same values the real closed form gives)
        let t_raw = t.raw();
        let zero = T::zero();
        let mut w: Vec<Complex<T::Real>> = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            let sub = if i + 1 < n { t_raw[(i + 1) + i * n] } else { zero };
            if i + 1 < n && sub != zero {
                let a = <Complex<T::Real> as From<T>>::from(t_raw[i + i * n]);
                let b = <Complex<T::Real> as From<T>>::from(t_raw[i + (i + 1) * n]);
                let c = <Complex<T::Real> as From<T>>::from(sub);
                let d = <Complex<T::Real> as From<T>>::from(t_raw[(i + 1) + (i + 1) * n]);
                let (lower, upper) = matfun_kernel::eigenvalues_of_complex_2x2(a, b, c, d);
                w.push(lower);
                w.push(upper);
                i += 2;
            } else {
                w.push(<Complex<T::Real> as From<T>>::from(t_raw[i + i * n]));
                i += 1;
            }
        }
        let has_2x2 = real_form && matfun_kernel::has_2x2_blocks(t_raw, n, n);
        let strictly_tri = matfun_kernel::is_upper_triangular(t_raw, n, n);
        Ok(SchurPrepF { t, w, z: None, has_2x2, strictly_tri, shortcut: true })
    } else {
        let (t, w, vs) = GEES::default().a(a).build()?.run()?;
        // the driver may hand the factors back in the input's (row-major)
        // order; the kernel reads and the back transform need col-major
        let t_owned = if t.view().f_prefer() {
            t.into_owned()
        } else {
            let mut tc: Tensor<T, B, Ix2> = zeros_f(([n, n].f(), &device))?.into_dim::<Ix2>();
            tc.assign_f(t.view())?;
            tc
        };
        let z_owned = vs
            .map(|z| -> Result<Tensor<T, B, Ix2>> {
                if z.view().f_prefer() {
                    Ok(z.into_owned())
                } else {
                    let mut zc: Tensor<T, B, Ix2> = zeros_f(([n, n].f(), &device))?.into_dim::<Ix2>();
                    zc.assign_f(z.view())?;
                    Ok(zc)
                }
            })
            .transpose()?;
        let has_2x2 = real_form && matfun_kernel::has_2x2_blocks(t_owned.raw(), n, n);
        let strictly_tri = matfun_kernel::is_upper_triangular(t_owned.raw(), n, n);
        Ok(SchurPrepF { t: t_owned, w: w.raw().to_vec(), z: z_owned, has_2x2, strictly_tri, shortcut: false })
    }
}

/// `X = Z U Zᴴ` for a slice that was Schur-decomposed with vectors; `U`
/// itself for the shortcut (`Z = None`).
pub(crate) fn back_transform_f<T, B>(u: Tensor<T, B, Ix2>, z: Option<&Tensor<T, B, Ix2>>) -> Result<Tensor<T, B, Ix2>>
where
    T: BlasFloat,
    B: DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>
        + DeviceAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationNumAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>,
{
    let Some(z) = z else { return Ok(u) };
    let n = z.shape()[0];
    // Zᴴ = conj(Z)ᵀ through the scalar `conj` (the identity on a real dtype)
    let z_raw = z.raw();
    let conj = num::complex::ComplexFloat::conj;
    let data: Vec<T> = (0..n * n).map(|k| conj(z_raw[(k / n) + (k % n) * n])).collect();
    let zh = tensor_from_col_major_f(data, n, z.device())?;
    let zu = matmul_f(z.view(), u.view())?;
    matmul_f(zu.view(), zh.view())
}

/// An owned column-major `n x n` tensor of a raw buffer (the kernel output).
pub(crate) fn tensor_from_col_major_f<T, B>(data: Vec<T>, n: usize, device: &B) -> Result<Tensor<T, B, Ix2>>
where
    T: BlasFloat,
    B: DeviceAPI<T, Raw = Vec<T>> + DeviceCreationNumAPI<T>,
{
    let mut t: Tensor<T, B, Ix2> = zeros_f(([n, n].f(), device))?.into_dim::<Ix2>();
    t.view_mut().raw_mut().copy_from_slice(&data);
    Ok(t)
}

/// Re-wrap a tensor's entries through a closure, keeping its exact layout
/// (a `matmul` output is in the device order, a kernel result
/// column-major; the raw buffer is only meaningful under that layout).
pub fn map_entries_f<U, V, B, D>(x: &Tensor<U, B, D>, f: impl FnMut(&U) -> V) -> Result<Tensor<V, B, D>>
where
    D: DimAPI,
    B: DeviceAPI<U, Raw = Vec<U>> + DeviceAPI<V> + DeviceCreationAnyAPI<V, Raw = Vec<V>>,
{
    let data: Vec<V> = x.raw().iter().map(f).collect();
    let storage = x.device().outof_cpu_vec(data)?;
    Tensor::new_f(storage, x.layout().clone())
}

/// The complex counterpart of a real slice result (`re = x, im = 0`).
pub fn to_complex_tensor_f<T, B>(x: &Tensor<T, B, Ix2>) -> Result<Tensor<Complex<T::Real>, B, Ix2>>
where
    T: BlasFloat,
    Complex<T::Real>: BlasFloat + From<T>,
    B: DeviceAPI<T, Raw = Vec<T>>
        + DeviceAPI<Complex<T::Real>>
        + DeviceCreationAnyAPI<Complex<T::Real>, Raw = Vec<Complex<T::Real>>>,
{
    map_entries_f::<T, Complex<T::Real>, B, Ix2>(x, |v| <Complex<T::Real> as From<T>>::from(*v))
}

/// The dtype bounds shared by the matrix-function compositions: the four
/// LAPACK-backed dtypes only (`T::Real: num::Float` holds for each of them),
/// the complex counterpart usable as a storage in its own right, and the
/// scalar-level conversion into the complex counterpart.
/// The complex Schur form of a real one: the zebra copy of `T` and `Z` into
/// fresh complex buffers, then `rsf2csf` when the form carries 2x2 blocks
/// (SciPy's `_logm`: `if not np.array_equal(T, np.triu(T)): T, Z = rsf2csf(T, Z)`).
pub(crate) fn complexify_real_schur_f<T>(
    t: &[T],
    z: Option<&[T]>,
    n: usize,
    has_2x2: bool,
) -> (Vec<Complex<T::Real>>, Vec<Complex<T::Real>>)
where
    T: BlasFloat,
    Complex<T::Real>: BlasFloat + From<T>,
{
    let mut tc: Vec<Complex<T::Real>> = t.iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
    // without Schur vectors (the triangular shortcut, `Z = I`) the identity
    // stands in, so the rotations accumulate into the back-transform factor
    let mut zc: Vec<Complex<T::Real>> =
        z.map(|z| z.iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect()).unwrap_or_else(|| {
            let mut eye = vec![<Complex<T::Real> as num::Zero>::zero(); n * n];
            for i in 0..n {
                eye[i + i * n] = <Complex<T::Real> as num::One>::one();
            }
            eye
        });
    if has_2x2 {
        matfun_kernel::rsf2csf(&mut tc, &mut zc, n, n, n);
    }
    (tc, zc)
}

/// The branch rule of `sqrtm`: the real branch runs unless a real
/// eigenvalue is negative.
fn sqrtm_keep_real<T>(w: &[Complex<T>]) -> bool
where
    T: num::Float + PartialOrd + Copy,
{
    !w.iter().any(|lam| lam.im == num::Zero::zero() && lam.re < num::Zero::zero())
}

/// Whether a complex Schur form is singular: some block (1x1 or 2x2) has a
/// zero determinant. A zero diagonal entry alone is not singular: a
/// standardized 2x2 block carries the repeated diagonal `a`, which may be
/// zero while the block determinant `a^2 + b c > 0` (the rotation blocks).
fn schur_is_singular_complex<T>(tc: &[Complex<T>], n: usize) -> bool
where
    T: num::Float + PartialOrd + Copy,
{
    let mut j = 0;
    while j < n {
        let a = tc[j + j * n];
        if j == n - 1 || tc[(j + 1) + j * n].re == num::Zero::zero() && tc[(j + 1) + j * n].im == num::Zero::zero() {
            if a.re == num::Zero::zero() && a.im == num::Zero::zero() {
                return true;
            }
            j += 1;
        } else {
            let d = tc[(j + 1) + (j + 1) * n];
            let b = tc[j + (j + 1) * n];
            let c = tc[(j + 1) + j * n];
            if (a * d - b * c) == num::Complex::new(num::Zero::zero(), num::Zero::zero()) {
                return true;
            }
            j += 2;
        }
    }
    false
}

/// The real-form variant of [`schur_is_singular_complex`].
fn schur_is_singular_real<T>(t: &[T], n: usize) -> bool
where
    T: num::Zero + num::Num + Copy,
{
    let mut j = 0;
    while j < n {
        let a = t[j + j * n];
        if j == n - 1 || t[(j + 1) + j * n] == num::Zero::zero() {
            if a == num::Zero::zero() {
                return true;
            }
            j += 1;
        } else {
            let d = t[(j + 1) + (j + 1) * n];
            let b = t[j + (j + 1) * n];
            let c = t[(j + 1) + j * n];
            if a * d - b * c == num::Zero::zero() {
                return true;
            }
            j += 2;
        }
    }
    false
}

/// The branch rule of `logm`: the real kernel runs only on a strictly
/// triangular real form without a negative real eigenvalue. A form with 2x2
/// blocks takes the complex kernel (`rsf2csf`, SciPy's `_logm`); the result
/// is then real iff its imaginary part is everywhere negligible.
fn logm_keep_real<T>(w: &[Complex<T>], has_2x2: bool) -> bool
where
    T: num::Float + PartialOrd + Copy,
{
    !has_2x2 && !w.iter().any(|lam| lam.im == num::Zero::zero() && lam.re < num::Zero::zero())
}

/// The branch rule of the fractional `fractional_matrix_power`: the
/// real branch runs unless a real eigenvalue is negative or the Schur form
/// carries a 2x2 block (SciPy's `rsf2csf` on any non-triangular form).
fn fmp_keep_real<T>(w: &[Complex<T>], has_2x2: bool) -> bool
where
    T: num::Float + PartialOrd + Copy,
{
    !has_2x2 && !w.iter().any(|lam| lam.im == num::Zero::zero() && lam.re < num::Zero::zero())
}

/// The `sqrtm` value of one slice: `(real, complex)`, exactly one arm set.
pub(crate) fn ref_impl_matfun_sqrtm_slice_f<T, B>(
    prep: SchurPrepF<T, B>,
    device: &B,
) -> Result<MatrixFunctionResult<Tensor<T, B, Ix2>, Tensor<Complex<T::Real>, B, Ix2>>>
where
    T: BlasFloat,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let n = prep.t.shape()[0];
    let is_complex_input = is_complex_dtype::<T>();
    if is_complex_input {
        // a complex input runs entirely in its own dtype; the enum payload
        // types it as the complex counterpart, so the slice tensors are
        // rebuilt under that spelling (the values are already complex)
        let mut t = prep.t;
        matfun_kernel::sqrtm_recursion_complex(t.view_mut().raw_mut(), n, n, device)?;
        let data: Vec<Complex<T::Real>> = t.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
        let t = tensor_from_col_major_f(data, n, device)?;
        let z = match prep.z.as_ref() {
            Some(z) => {
                let data: Vec<Complex<T::Real>> =
                    z.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
                Some(tensor_from_col_major_f(data, n, device)?)
            },
            None => None,
        };
        let x: Tensor<Complex<T::Real>, B, Ix2> = back_transform_f(t, z.as_ref())?;
        return Ok(MatrixFunctionResult::Complex(x));
    }
    if sqrtm_keep_real(&prep.w) {
        let mut t = prep.t;
        matfun_kernel::sqrtm_recursion(t.view_mut().raw_mut(), n, n, device)?;
        Ok(MatrixFunctionResult::Real(back_transform_f(t, prep.z.as_ref())?))
    } else {
        let z_raw = prep.z.as_ref().map(|z| z.raw().as_slice());
        let (mut tc, zc) = complexify_real_schur_f(prep.t.raw(), z_raw, n, prep.has_2x2);
        matfun_kernel::sqrtm_recursion_complex(&mut tc, n, n, device)?;
        let u = tensor_from_col_major_f(tc, n, device)?;
        // the shortcut with 2x2 blocks: the rotations turned the identity
        // stand-in into the back-transform factor
        let z = if prep.z.is_some() || prep.has_2x2 { Some(tensor_from_col_major_f(zc, n, device)?) } else { None };
        Ok(MatrixFunctionResult::Complex(back_transform_f(u, z.as_ref())?))
    }
}

/// The `logm` value of one slice; a zero diagonal is an error.
pub(crate) fn ref_impl_matfun_logm_slice_f<T, B>(
    prep: SchurPrepF<T, B>,
    device: &B,
) -> Result<MatrixFunctionResult<Tensor<T, B, Ix2>, Tensor<Complex<T::Real>, B, Ix2>>>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T> + num::complex::ComplexFloat<Real = T::Real>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let n = prep.t.shape()[0];
    let is_complex_input = is_complex_dtype::<T>();
    if is_complex_input || !logm_keep_real(&prep.w, prep.has_2x2) {
        let z_raw = prep.z.as_ref().map(|z| z.raw().as_slice());
        let (tc, zc) = complexify_real_schur_f(prep.t.raw(), z_raw, n, prep.has_2x2);
        if schur_is_singular_complex(&tc, n) {
            rstsr_invalid!("logm: the matrix is singular; no logarithm exists")?;
        }
        let u = matfun_kernel::logm_triu(&tc, n, n, device)?;
        let u = tensor_from_col_major_f(u, n, device)?;
        let z = if prep.z.is_some() || prep.has_2x2 { Some(tensor_from_col_major_f(zc, n, device)?) } else { None };
        let x = back_transform_f(u, z.as_ref())?;
        if is_complex_input {
            return Ok(MatrixFunctionResult::Complex(x));
        }
        // a real input keeps the real arm when the imaginary part is
        // everywhere negligible (SciPy's `_maybe_real`: the log of a rotation)
        let im_max =
            x.raw().iter().fold(<T::Real as num::Zero>::zero(), |acc, v| <T::Real as num::Float>::max(acc, v.im.abs()));
        let is_double = core::mem::size_of::<T::Real>() == 8;
        if matfun_kernel::maybe_real(im_max, is_double) {
            let x_re = map_entries_f(&x, |v| <T as From<T::Real>>::from(v.re))?;
            return Ok(MatrixFunctionResult::Real(x_re));
        }
        Ok(MatrixFunctionResult::Complex(x))
    } else {
        if schur_is_singular_real(prep.t.raw(), n) {
            rstsr_invalid!("logm: the matrix is singular; no logarithm exists")?;
        }
        // the form is strictly triangular: the solves are triangular
        let u = matfun_kernel::logm_triu(prep.t.raw(), n, n, device)?;
        let u = tensor_from_col_major_f(u, n, device)?;
        Ok(MatrixFunctionResult::Real(back_transform_f(u, prep.z.as_ref())?))
    }
}

/// The integer power of one slice for the `fractional_matrix_power` paths:
/// binary exponentiation through GEMM, `inv` for a negative exponent.
pub(crate) fn integer_power_slice_f<T, B>(a: TensorView<'_, T, B, Ix2>, e: i64, device: &B) -> Result<Tensor<T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T> + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    let n = a.shape()[0];
    let (base, e) = if e < 0 {
        let inv = ref_impl_inv_f(a.into())?;
        (inv.into_owned(), -e)
    } else {
        (a.to_owned(), e)
    };
    let mut result: Option<Tensor<T, B, Ix2>> = None;
    let mut base = base;
    let mut e = e;
    while e > 0 {
        if e & 1 == 1 {
            result = Some(match result {
                Some(r) => matmul_f(r.view(), base.view())?,
                None => base.clone(),
            });
        }
        if e > 1 {
            base = matmul_f(base.view(), base.view())?;
        }
        e >>= 1;
    }
    match result {
        Some(r) => Ok(r),
        // e == 0: the identity
        None => {
            let mut eye: Tensor<T, B, Ix2> = zeros_f(([n, n], device))?.into_dim::<Ix2>();
            {
                let mut eye_mut = eye.view_mut();
                let raw = eye_mut.raw_mut();
                for i in 0..n {
                    raw[i + i * n] = <T as num::One>::one();
                }
            }
            Ok(eye)
        },
    }
}

/// The `funm` value of one slice: the Schur-Parlett evaluation with the
/// function applied to complex scalars in both dtype branches; the
/// real-input result is real iff the imaginary part is everywhere
/// negligible (`_maybe_real`, the batch-wide variant decided outside).
pub(crate) fn ref_impl_matfun_funm_slice_f<T, B, Func>(
    prep: SchurPrepF<T, B>,
    func: &Func,
    device: &B,
) -> Result<(bool, Tensor<Complex<T::Real>, B, Ix2>)>
where
    T: BlasFloat,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    Func: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let n = prep.t.shape()[0];
    let is_complex_input = is_complex_dtype::<T>();

    if is_complex_input {
        // the complex Schur form goes through the recurrence directly
        let mut f: Vec<Complex<T::Real>> =
            prep.t.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
        let tc: Vec<Complex<T::Real>> = prep.t.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
        matfun_kernel::parlett_recurrence(&mut f, &tc, n, n, n, func);
        let u = tensor_from_col_major_f(f, n, device)?;
        let x = back_transform_f(
            u,
            {
                match prep.z.as_ref() {
                    Some(z) => {
                        let data: Vec<Complex<T::Real>> =
                            z.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
                        Some(tensor_from_col_major_f(data, n, device)?)
                    },
                    None => None,
                }
            }
            .as_ref(),
        )?;
        Ok((false, x))
    } else {
        let z_raw = prep.z.as_ref().map(|z| z.raw().as_slice());
        let (tc, zc) = complexify_real_schur_f(prep.t.raw(), z_raw, n, prep.has_2x2);
        let mut f: Vec<Complex<T::Real>> = vec![<Complex<T::Real> as num::Zero>::zero(); n * n];
        matfun_kernel::parlett_recurrence(&mut f, &tc, n, n, n, func);
        let u = tensor_from_col_major_f(f, n, device)?;
        let z = if prep.z.is_some() || prep.has_2x2 { Some(tensor_from_col_major_f(zc, n, device)?) } else { None };
        let x = back_transform_f(u, z.as_ref())?;
        let im_max =
            x.raw().iter().fold(<T::Real as num::Zero>::zero(), |acc, v| <T::Real as num::Float>::max(acc, v.im.abs()));
        let is_double = core::mem::size_of::<T::Real>() == 8;
        Ok((matfun_kernel::maybe_real(im_max, is_double), x))
    }
}

/// The fractional `fractional_matrix_power` value of one slice: the
/// Schur-Pade remainder `A^a · A^b` (`a + b = p`, `-1 < b < 1`, the choice
/// by the `svdvals` condition estimate of SciPy), with the `funm` fallback
/// for a singular matrix and the error for a negative power of one. One
/// arm of the pair is set per slice.
pub(crate) fn ref_impl_matfun_fmp_slice_f<T, B>(
    a_orig: TensorView<'_, T, B, Ix2>,
    p: T::Real,
    prep: SchurPrepF<T, B>,
    device: &B,
) -> Result<(Option<Tensor<T, B, Ix2>>, Option<Tensor<Complex<T::Real>, B, Ix2>>)>
where
    T: BlasFloat + From<T::Real>,
    // Sync: the funm fallback closes over the fractional power
    T::Real: num::Float + num::FromPrimitive + Sync,
    Complex<T::Real>: BlasFloat + From<T> + num::complex::ComplexFloat<Real = T::Real>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let n = a_orig.shape()[0];
    let is_complex_input = is_complex_dtype::<T>();
    let keep_real = !is_complex_input && fmp_keep_real(&prep.w, prep.has_2x2);

    // the floor/ceil choice by the condition estimate (SciPy's
    // _fractional_matrix_power); s is descending by `svdvals`
    let (_u, s, _vt) = ref_impl_svd_simple_f(SVDArgs_ { a: a_orig.view().into(), full_matrices: None, driver: None })?;
    let s_raw = s.raw();
    let zero_r = <T::Real as num::Zero>::zero();
    let s_min = *s_raw.last().unwrap_or(&zero_r);
    if s_min != zero_r {
        let k2 = s_raw[0] / s_min;
        let p1 = p - p.floor();
        let p2 = p - p.ceil();
        let (a_int, b_frac) = if p1 * num::Float::powf(k2, <T::Real as num::One>::one() - p1) <= -p2 * k2 {
            (p.floor(), p1)
        } else {
            (p.ceil(), p2)
        };
        // the remainder `A^b` on the Schur form; `None` when the form is
        // singular (the inverse scaling and squaring diverges)
        // a singular form: some block (1x1 or 2x2) has a zero determinant
        let is_complex_input = is_complex_dtype::<T>();
        let singular = if is_complex_input {
            // T == Complex<T::Real> here (the identity `From` impl applies)
            let tc: Vec<Complex<T::Real>> =
                prep.t.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
            schur_is_singular_complex(&tc, n)
        } else if keep_real {
            schur_is_singular_real(prep.t.raw(), n)
        } else {
            let (tc, _zc) = complexify_real_schur_f(prep.t.raw(), None, n, prep.has_2x2);
            schur_is_singular_complex(&tc, n)
        };
        if !singular {
            let a_int = match num::ToPrimitive::to_i64(&a_int) {
                Some(v) => v,
                None => rstsr_invalid!("fractional_matrix_power: the power is not finite")?,
            };
            if keep_real {
                let u = matfun_kernel::remainder_matrix_power_triu(prep.t.raw(), n, n, b_frac, device)?;
                let r = tensor_from_col_major_f(u, n, device)?;
                let r = back_transform_f(r, prep.z.as_ref())?;
                let q = integer_power_slice_f(a_orig, a_int, device)?;
                return Ok((Some(matmul_f(q.view(), r.view())?), None));
            } else if is_complex_input {
                // the Schur form is already complex (no rsf2csf stage)
                let tc: Vec<Complex<T::Real>> =
                    prep.t.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
                let u = matfun_kernel::remainder_matrix_power_triu(&tc, n, n, b_frac, device)?;
                let u = tensor_from_col_major_f(u, n, device)?;
                // T == Complex<T::Real> here (the identity `From` impl); the
                // prepared z is already the column-major complex factor
                let z = prep.z.as_ref().map(to_complex_tensor_f).transpose()?;
                let r = back_transform_f(u, z.as_ref())?;
                let q = integer_power_slice_f(a_orig, a_int, device)?;
                let q_c: Vec<Complex<T::Real>> =
                    q.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
                let q_c = tensor_from_col_major_f(q_c, n, device)?;
                return Ok((None, Some(matmul_f(q_c.view(), r.view())?)));
            } else {
                let z_raw = prep.z.as_ref().map(|z| z.raw().as_slice());
                let (tc, zc) = complexify_real_schur_f(prep.t.raw(), z_raw, n, prep.has_2x2);
                let u = matfun_kernel::remainder_matrix_power_triu(&tc, n, n, b_frac, device)?;
                let u = tensor_from_col_major_f(u, n, device)?;
                let z =
                    if prep.z.is_some() || prep.has_2x2 { Some(tensor_from_col_major_f(zc, n, device)?) } else { None };
                let r = back_transform_f(u, z.as_ref())?;
                let q = integer_power_slice_f(a_orig, a_int, device)?;
                let q_c: Vec<Complex<T::Real>> =
                    q.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
                let q_c = tensor_from_col_major_f(q_c, n, device)?;
                return Ok((None, Some(matmul_f(q_c.view(), r.view())?)));
            }
        }
    }
    // the remainder path failed or the matrix is singular
    if p < zero_r {
        rstsr_invalid!("fractional_matrix_power: the matrix is singular and the power is negative; no value exists")?;
    }
    // the funm fallback: A^floor(p) . funm(A, x^(p - floor(p)))
    let b = p - p.floor();
    let a_int = match num::ToPrimitive::to_i64(&p.floor()) {
        Some(v) => v,
        None => rstsr_invalid!("fractional_matrix_power: the power is not finite")?,
    };
    let func_powf =
        |z: &Complex<T::Real>| -> Complex<T::Real> { <Complex<T::Real> as num::complex::ComplexFloat>::powf(*z, b) };
    let (maybe_real, f) = ref_impl_matfun_funm_slice_f(prep, &func_powf, device)?;
    let q = integer_power_slice_f(a_orig, a_int, device)?;
    if maybe_real && !is_complex_input {
        // the imaginary parts are negligible: keep the real part in the
        // layout of `f` (a back-transform output, in the device order)
        let f_re = map_entries_f(&f, |v| <T as From<T::Real>>::from(v.re))?;
        return Ok((Some(matmul_f(q.view(), f_re.view())?), None));
    }
    let q_c: Vec<Complex<T::Real>> = q.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
    let q_c = tensor_from_col_major_f(q_c, n, device)?;
    Ok((None, Some(matmul_f(q_c.view(), f.view())?)))
}

/// The stack plumbing shared by the four matrix functions: the batch
/// layout, the one column-major conversion of the whole stack, the
/// per-slice Schur preparation kept across the two passes, the
/// batch-wide real-vs-complex variant (complex as soon as one slice's
/// runner produced the complex arm), and the fresh output stacks in the
/// device order. Zero size makes no driver call.
pub(crate) fn ref_impl_matfun_stack_f<T, B, Run>(
    a: TensorReference<'_, T, B, IxD>,
    entry: &'static str,
    allow_quasi_shortcut: bool,
    run: Run,
) -> Result<(Option<Tensor<T, B, IxD>>, Option<Tensor<Complex<T::Real>, B, IxD>>)>
where
    T: BlasFloat,
    T::Real: num::Float,
    Complex<T::Real>: BlasFloat + From<T>,
    Run: Fn(
        SchurPrepF<T, B>,
        TensorView<'_, T, B, Ix2>,
        &B,
    ) -> Result<(Option<Tensor<T, B, Ix2>>, Option<Tensor<Complex<T::Real>, B, Ix2>>)>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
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
    let n_batch = stack.len();
    if n == 0 || n_batch == 0 {
        // the empty result carries the batch shape, no driver call; the
        // arm follows the input's dtype (a complex input stays complex)
        let is_complex_input = is_complex_dtype::<T>();
        if is_complex_input {
            let out: Tensor<Complex<T::Real>, B, IxD> =
                zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?;
            return Ok((None, Some(out)));
        } else {
            let out = zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?;
            return Ok((Some(out), None));
        }
    }

    let nthreads = ref_blas_num_threads(&device);
    let task = || -> Result<(Option<Tensor<T, B, IxD>>, Option<Tensor<Complex<T::Real>, B, IxD>>)> {
        // one conversion of the whole stack to the device order (the
        // matrix slices become contiguous for the `?GEES` bridges); an
        // in-order owned input is reused as the converted buffer, but only
        // its view is read afterwards, so the caller's values are kept. The
        // conversion keeps the logical axis order, so the split follows the
        // device order too.
        let converted = overwritable_convert_with_order(a, order)?;
        let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;

        // pass 1: the Schur forms
        let mut preps = Vec::with_capacity(n_batch);
        for i in 0..n_batch {
            let slice = stack_slice_at(converted.view(), &converted_stack, i)?.into_dim::<Ix2>();
            preps.push(schur_prepare_f(slice.view(), allow_quasi_shortcut)?);
        }

        // pass 2: the per-slice values (the runner also sees the original
        // slice, in the device order, for the entries that need it)
        let mut real_arms: Vec<Option<Tensor<T, B, Ix2>>> = Vec::with_capacity(n_batch);
        let mut complex_arms: Vec<Option<Tensor<Complex<T::Real>, B, Ix2>>> = Vec::with_capacity(n_batch);
        for (i, prep) in preps.into_iter().enumerate() {
            let a_orig = stack_slice_at(converted.view(), &converted_stack, i)?.into_dim::<Ix2>();
            let (r, c) = run(prep, a_orig.view(), &device)?;
            real_arms.push(r);
            complex_arms.push(c);
        }
        let variant_complex = complex_arms.iter().any(|c| c.is_some());

        let block = || zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device));
        let block_c = || zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device));
        if variant_complex {
            let mut out = block_c()?;
            let out_stack = StackLayout::new(out.view().layout(), 2, order)?;
            for i in 0..n_batch {
                let mut slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?.into_dim::<Ix2>();
                match (&complex_arms[i], &real_arms[i]) {
                    (Some(x), _) => slice.assign_f(x.view())?,
                    (None, Some(x)) => {
                        // the slice stayed real while the batch went complex:
                        // re = x, im = 0, in the slice's own layout
                        slice.assign_f(to_complex_tensor_f(x)?.view())?
                    },
                    (None, None) => {},
                }
            }
            Ok((None, Some(out)))
        } else {
            let mut out = block()?;
            let out_stack = StackLayout::new(out.view().layout(), 2, order)?;
            for (i, arm) in real_arms.iter().enumerate() {
                let mut slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?.into_dim::<Ix2>();
                if let Some(x) = arm {
                    slice.assign_f(x.view())?;
                }
            }
            Ok((Some(out), None))
        }
    };
    device.with_blas_num_threads(nthreads, task)
}

/// `sqrtm` of a stack: the principal square root per matrix slice.
pub fn ref_impl_matfun_sqrtm_f<T, B>(
    a: TensorReference<'_, T, B, IxD>,
) -> Result<(Option<Tensor<T, B, IxD>>, Option<Tensor<Complex<T::Real>, B, IxD>>)>
where
    T: BlasFloat,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_stack_f(a, "sqrtm", true, |prep, _a_orig, device| {
        let result = ref_impl_matfun_sqrtm_slice_f(prep, device)?;
        Ok(match result {
            MatrixFunctionResult::Real(x) => (Some(x), None),
            MatrixFunctionResult::Complex(x) => (None, Some(x)),
        })
    })
}

/// `logm` of a stack: the principal logarithm per matrix slice; a singular
/// matrix is an error.
pub fn ref_impl_matfun_logm_f<T, B>(
    a: TensorReference<'_, T, B, IxD>,
) -> Result<(Option<Tensor<T, B, IxD>>, Option<Tensor<Complex<T::Real>, B, IxD>>)>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T> + num::complex::ComplexFloat<Real = T::Real>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_stack_f(a, "logm", true, |prep, _a_orig, device| {
        let result = ref_impl_matfun_logm_slice_f(prep, device)?;
        Ok(match result {
            MatrixFunctionResult::Real(x) => (Some(x), None),
            MatrixFunctionResult::Complex(x) => (None, Some(x)),
        })
    })
}

/// `fractional_matrix_power` of a stack for a fractional `p`; the integer
/// case is `matrix_power` and lives on the entry level.
pub fn ref_impl_matfun_fmp_f<T, B>(
    a: TensorReference<'_, T, B, IxD>,
    p: T::Real,
) -> Result<(Option<Tensor<T, B, IxD>>, Option<Tensor<Complex<T::Real>, B, IxD>>)>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive + Sync,
    Complex<T::Real>: BlasFloat + From<T> + num::complex::ComplexFloat<Real = T::Real>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_stack_f(a, "fractional_matrix_power", true, |prep, a_orig, device| {
        ref_impl_matfun_fmp_slice_f(a_orig, p, prep, device)
    })
}

/// `funm` of a stack: the Schur-Parlett evaluation with the function seeing
/// complex scalars; the batch variant follows `_maybe_real`.
pub fn ref_impl_matfun_funm_f<T, B, Func>(
    a: TensorReference<'_, T, B, IxD>,
    func: &Func,
) -> Result<(Option<Tensor<T, B, IxD>>, Option<Tensor<Complex<T::Real>, B, IxD>>)>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    Func: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_stack_f(a, "funm", true, |prep, _a_orig, device| {
        let (maybe_real, x) = ref_impl_matfun_funm_slice_f(prep, func, device)?;
        if maybe_real {
            // SciPy's funm returns the real part when the imaginary part is
            // everywhere negligible, in the layout of the back-transform output
            let x = map_entries_f(&x, |v| <T as From<T::Real>>::from(v.re))?;
            Ok((Some(x), None))
        } else {
            Ok((None, Some(x)))
        }
    })
}

/// Whether a matrix slice may hand its `raw()` to a kernel directly:
/// tightly column-major and at the storage origin (`raw()` is the whole
/// parent storage, blind to the slice offset; a batched `1 x 1` slice is
/// trivially f-contiguous at a nonzero offset).
fn matfun_slice_is_tight_at_origin<T, B>(a: &TensorView<'_, T, B, Ix2>) -> bool
where
    T: BlasFloat,
    B: DeviceRawAPI<T>,
{
    a.f_contig() && a.layout().offset() == 0
}

/// The `expm` value of one slice: a tight col-major buffer through the
/// scaling-and-squaring kernel, rebuilt as an owned column-major tensor.
pub(crate) fn ref_impl_matfun_expm_slice_f<T, B>(a: TensorView<'_, T, B, Ix2>, device: &B) -> Result<Tensor<T, B, Ix2>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    let n = a.shape()[0];
    let a_owned;
    let a_view = if matfun_slice_is_tight_at_origin(&a) {
        a
    } else {
        a_owned = a.to_contig_f(ColMajor)?.into_owned();
        a_owned.view()
    };
    let data = matfun_kernel::expm_kernel(a_view.raw(), n, device)?;
    tensor_from_col_major_f(data, n, device)
}

/// `expm` of a stack: the matrix exponential per matrix slice; the dtype
/// never changes, so the result is a plain tensor.
pub fn ref_impl_matfun_expm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner = stack.inner_shape();
    rstsr_assert_eq!(
        inner[0],
        inner[1],
        InvalidLayout,
        "expm: matrix a must be square, got {}x{}",
        inner[0],
        inner[1]
    )?;
    let n = inner[0];
    let n_batch = stack.len();
    if n == 0 || n_batch == 0 {
        // the empty result carries the batch shape and the input dtype, no
        // driver call
        return zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device));
    }

    let nthreads = ref_blas_num_threads(&device);
    let task = || -> Result<Tensor<T, B, IxD>> {
        // one conversion of the whole stack to the device order (the slices
        // become contiguous); an in-order owned input is reused as the
        // converted buffer, but only its view is read afterwards
        let converted = overwritable_convert_with_order(a, order)?;
        let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
        let mut out = zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?;
        let out_stack = StackLayout::new(out.view().layout(), 2, order)?;
        for i in 0..n_batch {
            let slice = stack_slice_at(converted.view(), &converted_stack, i)?.into_dim::<Ix2>();
            let x = ref_impl_matfun_expm_slice_f(slice.view(), &device)?;
            let mut out_slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?.into_dim::<Ix2>();
            out_slice.assign_f(x.view())?;
        }
        Ok(out)
    };
    device.with_blas_num_threads(nthreads, task)
}

/* #region matfun trig / hyperbolic */

/// The `expm` evaluations the hyperbolic functions share: `expm(A)` and
/// `expm(-A)` as tight column-major buffers.
pub(crate) fn ref_impl_matfun_hyper_expm_pair_raw_f<T, B>(a: &[T], n: usize, device: &B) -> Result<(Vec<T>, Vec<T>)>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    let ea = matfun_kernel::expm_kernel(a, n, device)?;
    let na: Vec<T> = a.iter().map(|&v| -v).collect();
    let ema = matfun_kernel::expm_kernel(&na, n, device)?;
    Ok((ea, ema))
}

/// The `expm` evaluations the trigonometric functions share: `expm(i A)`
/// always; also `expm(-i A)` when the input dtype is complex (SciPy's
/// `cosm`/`sinm` extract the parts of one call for a real input). The
/// `i A` buffer is a component swap of the input, no dtype change.
pub(crate) fn ref_impl_matfun_trig_expm_pair_raw_f<T, B>(
    a: &[T],
    n: usize,
    device: &B,
) -> Result<(Vec<Complex<T::Real>>, Option<Vec<Complex<T::Real>>>)>
where
    T: BlasFloat,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let ai: Vec<Complex<T::Real>> = a
        .iter()
        .map(|&v| {
            let z = <Complex<T::Real> as From<T>>::from(v);
            Complex::new(-z.im, z.re)
        })
        .collect();
    let eia = matfun_kernel::expm_kernel::<Complex<T::Real>, B>(&ai, n, device)?;
    if is_complex_dtype::<T>() {
        let nai: Vec<Complex<T::Real>> = ai.iter().map(|&z| -z).collect();
        let emia = matfun_kernel::expm_kernel::<Complex<T::Real>, B>(&nai, n, device)?;
        Ok((eia, Some(emia)))
    } else {
        Ok((eia, None))
    }
}

/// The matrix cosine and sine of one slice from one `expm(i A)` pair: the
/// real parts of the single call for a real input (SciPy's `.real` /
/// `.imag`), the half sums for a complex input.
pub(crate) fn ref_impl_matfun_cos_sin_raw_f<T, B>(a: &[T], n: usize, device: &B) -> Result<(Vec<T>, Vec<T>)>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    let (eia, emia) = ref_impl_matfun_trig_expm_pair_raw_f(a, n, device)?;
    let mut cos = Vec::with_capacity(n * n);
    let mut sin = Vec::with_capacity(n * n);
    match emia {
        Some(emia) => {
            let half = <T::Real as num::FromPrimitive>::from_f64(0.5).unwrap();
            for (&x, &y) in eia.iter().zip(&emia) {
                let (s, d) = (x + y, x - y);
                cos.push(matfun_kernel::into_scalar_keep_real::<T>(Complex::new(half * s.re, half * s.im)));
                sin.push(matfun_kernel::into_scalar_keep_real::<T>(Complex::new(half * d.im, -half * d.re)));
            }
        },
        None => {
            for &z in &eia {
                cos.push(<T as From<T::Real>>::from(z.re));
                sin.push(<T as From<T::Real>>::from(z.im));
            }
        },
    }
    Ok((cos, sin))
}

/// `X = M^-1 B` of one slice through `?GESV` (SciPy composes `tanm` /
/// `tanhm` over its `solve`); a singular `M` raises through the standard
/// LAPACK error mapping.
pub(crate) fn ref_impl_matfun_trig_solve_raw_f<T, B>(m: &[T], b: &[T], n: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let m_t = asarray_f((m.to_vec(), [n, n].f(), device))?.into_dim::<Ix2>();
    let mut b_t = asarray_f((b.to_vec(), [n, n].f(), device))?.into_dim::<Ix2>();
    let (_lu, _piv, x) = GESV::default().a(m_t.view()).b(b_t.view_mut()).build()?.run()?;
    Ok(x.into_owned().raw().clone())
}

/// One trig / hyperbolic slice: a tight col-major buffer through the raw
/// body, rebuilt as an owned column-major tensor.
pub(crate) fn ref_impl_matfun_trig_slice_f<T, B, F>(
    a: TensorView<'_, T, B, Ix2>,
    device: &B,
    kernel: F,
) -> Result<Tensor<T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
    F: FnOnce(&[T], usize, &B) -> Result<Vec<T>>,
{
    let n = a.shape()[0];
    let a_owned;
    let a_view = if matfun_slice_is_tight_at_origin(&a) {
        a
    } else {
        a_owned = a.to_contig_f(ColMajor)?.into_owned();
        a_owned.view()
    };
    let data = kernel(a_view.raw(), n, device)?;
    tensor_from_col_major_f(data, n, device)
}

/// The shared stack walk of the trigonometric / hyperbolic entries (the
/// `expm` walk with the per-slice step parameterized); `name` appears in
/// the square-shape error.
pub fn ref_impl_matfun_trig_stack_f<T, B, F>(
    a: TensorReference<'_, T, B, IxD>,
    name: &str,
    slice_fn: F,
) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
    F: Fn(TensorView<'_, T, B, Ix2>, &B) -> Result<Tensor<T, B, Ix2>>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner = stack.inner_shape();
    rstsr_assert_eq!(
        inner[0],
        inner[1],
        InvalidLayout,
        "{}: matrix a must be square, got {}x{}",
        name,
        inner[0],
        inner[1]
    )?;
    let n = inner[0];
    let n_batch = stack.len();
    if n == 0 || n_batch == 0 {
        // the empty result carries the batch shape and the input dtype, no
        // driver call
        return zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device));
    }

    let nthreads = ref_blas_num_threads(&device);
    let task = || -> Result<Tensor<T, B, IxD>> {
        // one conversion of the whole stack to the device order (the slices
        // become contiguous); an in-order owned input is reused as the
        // converted buffer, but only its view is read afterwards
        let converted = overwritable_convert_with_order(a, order)?;
        let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
        let mut out = zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?;
        let out_stack = StackLayout::new(out.view().layout(), 2, order)?;
        for i in 0..n_batch {
            let slice = stack_slice_at(converted.view(), &converted_stack, i)?.into_dim::<Ix2>();
            let x = slice_fn(slice.view(), &device)?;
            let mut out_slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?.into_dim::<Ix2>();
            out_slice.assign_f(x.view())?;
        }
        Ok(out)
    };
    device.with_blas_num_threads(nthreads, task)
}

/// `cosm` of a stack: the matrix cosine per matrix slice (SciPy composes
/// over `expm`; a real input takes the real part of one `expm(i A)` call).
pub fn ref_impl_matfun_cosm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_trig_stack_f(a, "cosm", |v, device| {
        ref_impl_matfun_trig_slice_f(v, device, |raw, n, device| Ok(ref_impl_matfun_cos_sin_raw_f(raw, n, device)?.0))
    })
}

/// `sinm` of a stack: the matrix sine per matrix slice (SciPy composes
/// over `expm`; a real input takes the imaginary part of one `expm(i A)`
/// call).
pub fn ref_impl_matfun_sinm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_trig_stack_f(a, "sinm", |v, device| {
        ref_impl_matfun_trig_slice_f(v, device, |raw, n, device| Ok(ref_impl_matfun_cos_sin_raw_f(raw, n, device)?.1))
    })
}

/// `tanm` of a stack: `solve(cosm, sinm)` per matrix slice; a singular
/// cosine raises through the standard LAPACK error mapping.
pub fn ref_impl_matfun_tanm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    B: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_trig_stack_f(a, "tanm", |v, device| {
        ref_impl_matfun_trig_slice_f(v, device, |raw, n, device| {
            let (cos, sin) = ref_impl_matfun_cos_sin_raw_f(raw, n, device)?;
            ref_impl_matfun_trig_solve_raw_f(&cos, &sin, n, device)
        })
    })
}

/// `coshm` of a stack: `0.5 (expm(A) + expm(-A))` per matrix slice.
pub fn ref_impl_matfun_coshm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    ref_impl_matfun_trig_stack_f(a, "coshm", |v, device| {
        ref_impl_matfun_trig_slice_f(v, device, |raw, n, device| {
            let (ea, ema) = ref_impl_matfun_hyper_expm_pair_raw_f(raw, n, device)?;
            let half = <T as num::FromPrimitive>::from_f64(0.5).unwrap();
            Ok(ea.iter().zip(&ema).map(|(&x, &y)| (x + y) * half).collect())
        })
    })
}

/// `sinhm` of a stack: `0.5 (expm(A) - expm(-A))` per matrix slice.
pub fn ref_impl_matfun_sinhm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    ref_impl_matfun_trig_stack_f(a, "sinhm", |v, device| {
        ref_impl_matfun_trig_slice_f(v, device, |raw, n, device| {
            let (ea, ema) = ref_impl_matfun_hyper_expm_pair_raw_f(raw, n, device)?;
            let half = <T as num::FromPrimitive>::from_f64(0.5).unwrap();
            Ok(ea.iter().zip(&ema).map(|(&x, &y)| (x - y) * half).collect())
        })
    })
}

/// `tanhm` of a stack: `solve(coshm, sinhm)` per matrix slice; a singular
/// hyperbolic cosine raises through the standard LAPACK error mapping.
pub fn ref_impl_matfun_tanhm_f<T, B>(a: TensorReference<'_, T, B, IxD>) -> Result<Tensor<T, B, IxD>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    B: LapackDriverAPI<T>,
{
    ref_impl_matfun_trig_stack_f(a, "tanhm", |v, device| {
        ref_impl_matfun_trig_slice_f(v, device, |raw, n, device| {
            let (ea, ema) = ref_impl_matfun_hyper_expm_pair_raw_f(raw, n, device)?;
            let half = <T as num::FromPrimitive>::from_f64(0.5).unwrap();
            let ch: Vec<T> = ea.iter().zip(&ema).map(|(&x, &y)| (x + y) * half).collect();
            let sh: Vec<T> = ea.iter().zip(&ema).map(|(&x, &y)| (x - y) * half).collect();
            ref_impl_matfun_trig_solve_raw_f(&ch, &sh, n, device)
        })
    })
}

/* #endregion */

/* #endregion */

/* #region inv */

pub fn ref_impl_inv_f<T, B>(a: TensorReference<T, B, Ix2>) -> Result<TensorMutable<T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let task = || {
        let (mut a, ipiv) = GETRF::default().a(a).build()?.run()?;
        GETRI::default().a(a.view_mut()).ipiv(ipiv.view()).build()?.run()?;
        Ok(a.clone_to_mut())
    };
    device.with_blas_num_threads(nthreads, task)
}

/* #endregion */

/* #region pinv */

pub fn ref_impl_pinv_f<T, B>(
    a: TensorView<T, B, Ix2>,
    atol: Option<T::Real>,
    rtol: Option<T::Real>,
) -> Result<PinvResult<Tensor<T, B, Ix2>>>
where
    T: BlasFloat,
    T::Real: FromPrimitive,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let task = || {
        // compute rcond value
        let atol = atol.unwrap_or(T::Real::zero());
        let rtol = rtol.unwrap_or({
            let [m, n] = *a.shape();
            let mnmax = T::Real::from_usize(m.max(n)).unwrap();
            mnmax * T::Real::epsilon()
        });
        if let (s, Some(u), Some(vt)) = GESDD::default().a(a).full_matrices(false).build()?.run()? {
            let maxs = s.max_all();
            let val = atol + rtol * maxs;
            let rank = s.raw().iter().take_while(|&&x| x > val).count();
            let mut u = u.into_slice((.., ..rank));
            u /= s.i((None, ..rank));
            let a_pinv = GEMM::default()
                .a(vt.i((..rank, ..)).into_reverse_axes().into_dim())
                .b(u.t().into_dim())
                .order(device.default_order())
                .build()?
                .run()?
                .into_owned();
            let pinv = a_pinv.conj();
            Ok(PinvResult { pinv, rank })
        } else {
            unreachable!()
        }
    };
    device.with_blas_num_threads(nthreads, task)
}

/* #endregion */

/* #region solve_general */

pub fn ref_impl_solve_general_f<'b, T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    b: TensorReference<'b, T, B, Ix2>,
) -> Result<TensorMutable<'b, T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
    let nthreads = ref_blas_num_threads(&device);
    let task = || GESV::default().a(a).b(b).build()?.run();
    let result = device.with_blas_num_threads(nthreads, task)?;
    let (_lu, _piv, x) = result;
    Ok(x.clone_to_mut())
}

/* #endregion */

/* #region solve_symmetric */

pub fn ref_impl_solve_symmetric_f<'b, T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    b: TensorReference<'b, T, B, Ix2>,
    hermi: bool,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'b, T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
    let nthreads = ref_blas_num_threads(&device);
    let uplo = uplo.unwrap_or_else(|| match device.default_order() {
        RowMajor => Lower,
        ColMajor => Upper,
    });
    let task = || match hermi {
        false => SYSV::<_, _, false>::default().a(a.view()).b(b).uplo(uplo).build()?.run(),
        true => SYSV::<_, _, true>::default().a(a.view()).b(b).uplo(uplo).build()?.run(),
    };
    let result = device.with_blas_num_threads(nthreads, task)?;
    let (_udut, _piv, x) = result;
    Ok(x.clone_to_mut())
}

/* #endregion */

/* #region solve_triangular */

pub fn ref_impl_solve_triangular_f<'b, T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    b: TensorReference<'b, T, B, Ix2>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'b, T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
    let nthreads = ref_blas_num_threads(&device);
    let task = || TRSM::default().a(a.view()).b(b).uplo(uplo).build()?.run();
    let result = device.with_blas_num_threads(nthreads, task)?;
    Ok(result.clone_to_mut())
}

/* #endregion */

/* #region slogdet */

pub fn ref_impl_slogdet_f<T, B>(a: TensorReference<T, B, Ix2>) -> Result<(T, T::Real)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let task = || {
        let (a, piv) = GETRF::default().a(a).build()?.run()?;
        // pivot indices that may cause sign change
        let mut change_sign = 0;
        let m = piv.shape()[0];
        for i in 0..m {
            if piv[[i]] != i as blas_int {
                change_sign += 1;
            }
        }
        // accumulate diagonal values
        let diag_vals = a.view().into_diagonal(());
        let diag_abs = (&diag_vals).abs();
        let diag_sgn = diag_vals.sign();
        let acc_sgn = diag_sgn.prod();
        let acc_sgn = if change_sign % 2 == 0 { acc_sgn } else { -acc_sgn };
        let acc_abs = rt::log(diag_abs).sum();
        Ok((acc_sgn, acc_abs))
    };
    device.with_blas_num_threads(nthreads, task)
}

/// n-dim `slogdet` over the batch dims (row-major: matrix = last two; col-major: first two).
pub fn ref_impl_slogdet_nd_f<T, B>(a: TensorView<'_, T, B, IxD>) -> Result<(Tensor<T, B, IxD>, Tensor<T::Real, B, IxD>)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    use crate::stack::{stack_slice_at, StackLayout};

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

    let batch_shape = stack.batch_shape().to_vec();
    let mut sign: Tensor<T, B, IxD> = zeros_f((batch_shape.clone(), &device))?;
    let mut logabsdet: Tensor<T::Real, B, IxD> = zeros_f((batch_shape, &device))?;
    let mut sign_offsets = IterLayout::new(sign.layout(), TensorIterOrder::C)?;
    let mut log_offsets = IterLayout::new(logabsdet.layout(), TensorIterOrder::C)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at(a.view(), &stack, i)?.into_dim::<Ix2>();
        let (s, l) = ref_impl_slogdet_f(slice.into())?;
        sign.raw_mut()[sign_offsets.next().unwrap_or(i)] = s;
        logabsdet.raw_mut()[log_offsets.next().unwrap_or(i)] = l;
    }
    Ok((sign, logabsdet))
}

/* #endregion */

/* #region svd */

pub fn ref_impl_svd_simple_f<'a, T, B>(
    svd_args: SVDArgs_<'a, B, T>,
) -> Result<(Option<Tensor<T, B, Ix2>>, Tensor<T::Real, B, Ix1>, Option<Tensor<T, B, Ix2>>)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let SVDArgs_ { a, full_matrices, driver } = svd_args;
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let (full_matrices, compute_uv) = match full_matrices {
        Some(true) => (true, true),
        Some(false) => (false, true),
        None => (false, false),
    };

    let driver = driver.unwrap_or("gesdd");
    match driver {
        "gesvd" => {
            let task =
                || GESVD::default().a(a.view()).full_matrices(full_matrices).compute_uv(compute_uv).build()?.run();
            let (s, u, vt, _) = device.with_blas_num_threads(nthreads, task)?;
            Ok((u, s, vt))
        },
        "gesdd" => {
            let task =
                || GESDD::default().a(a.view()).full_matrices(full_matrices).compute_uv(compute_uv).build()?.run();
            let (s, u, vt) = device.with_blas_num_threads(nthreads, task)?;
            Ok((u, s, vt))
        },
        _ => rstsr_invalid!(driver)?,
    }
}

/* #endregion */

/* #region lstsq */

/// Single-slice GELSD under the device BLAS thread policy (same pattern as
/// the `svd` entries of this module).
pub fn ref_impl_lstsq_f<'a, T, B>(
    lstsq_args: GELSD_<'a, B, T>,
) -> Result<(Tensor<T, B, Ix2>, Tensor<T::Real, B, Ix1>, usize, Option<Tensor<T::Real, B, Ix1>>)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let GELSD_ { a, b, rcond } = lstsq_args;
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    device.with_blas_num_threads(nthreads, || GELSD::default().a(a).b(b).rcond(rcond).build()?.run())
}

/* #endregion */

/* #region lu */

/// Row indices of the permutation `A = L[P] @ U` from the 0-based `?GETRF`
/// pivots of a matrix with `m` rows: the pivot swaps applied in reverse
/// order to `0..m`.
pub fn lu_ipiv_to_perm(ipiv: &[usize], m: usize) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..m).collect();
    for i in (0..ipiv.len()).rev() {
        perm.swap(i, ipiv[i]);
    }
    perm
}

/// The inverse of [`lu_ipiv_to_perm`]: the 0-based `?GETRF` pivot sequence
/// that produces the row indices `p` of `A = L[P] @ U`.
pub fn lu_perm_to_ipiv(p: &[usize]) -> Vec<usize> {
    let n = p.len();
    let mut arr = p.to_vec();
    // position of every row in `arr`
    let mut pos = vec![0usize; n];
    for (i, &v) in arr.iter().enumerate() {
        pos[v] = i;
    }
    let mut ipiv = vec![0usize; n];
    for i in 0..n {
        let j = pos[i];
        ipiv[i] = j;
        arr.swap(i, j);
        pos[arr[i]] = i;
        pos[arr[j]] = j;
    }
    ipiv
}

/// LU factorization of one 2-D slice under the device BLAS thread policy:
/// the packed factors, the 0-based pivots as `usize`, and LAPACK's `info`
/// (`info = i > 0`: `U(i, i)` is exactly zero; the factors are complete).
pub fn ref_impl_lu_factor_f<'a, T, B>(
    a: TensorReference<'a, T, B, Ix2>,
) -> Result<(TensorMutable<'a, T, B, Ix2>, Vec<usize>, usize)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let task = || GETRF::default().a(a).build()?.run_with_info();
    let (lu, ipiv, info) = device.with_blas_num_threads(nthreads, task)?;
    let ipiv = ipiv.raw().iter().map(|&v| v as usize).collect();
    let info = usize::try_from(info).unwrap_or(0);
    Ok((lu, ipiv, info))
}

/// `lu` factors of one slice, written into pre-zeroed buffers: factor the
/// scratch `a` in place, store the row indices in `p: (M,)`, `U` in
/// `u: (K, N)` and `L` in `l: (M, K)` — or the permuted `P L` when
/// `permute_l` is set.
pub fn ref_impl_lu_into_f<T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    mut p: TensorMut<'_, usize, B, Ix1>,
    mut l: TensorMut<'_, T, B, Ix2>,
    mut u: TensorMut<'_, T, B, Ix2>,
    permute_l: bool,
) -> Result<()>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let (lu, ipiv, _info) = ref_impl_lu_factor_f(a)?;
    let perm = lu_ipiv_to_perm(&ipiv, l.shape()[0]);
    let offsets: Vec<usize> = IterLayout::new(p.layout(), TensorIterOrder::C)?.collect();
    let raw = p.raw_mut();
    for (dst, &src) in offsets.iter().zip(perm.iter()) {
        raw[*dst] = src;
    }

    let [m, k] = *l.shape();
    let n = u.shape()[1];
    let lu = lu.view();
    for i in 0..k {
        u.i_mut((i, i..n)).assign_f(lu.i((i, i..n)))?;
    }
    if permute_l {
        for i in 0..m {
            let r = perm[i];
            let c = r.min(k);
            if c > 0 {
                l.i_mut((i, 0..c)).assign_f(lu.i((r, 0..c)))?;
            }
            if r < k {
                l[[i, r]] = T::one();
            }
        }
    } else {
        for j in 0..k {
            l.i_mut((j + 1..m, j)).assign_f(lu.i((j + 1..m, j)))?;
        }
        l.diagonal_mut(None).fill(T::one());
    }
    Ok(())
}

/// Apply the 0-based `?GETRF` pivots to the rows of `b` in place (`?LASWP`:
/// forward through the pivots for `A x = b`, backward for `Aᵀ x = b`).
pub fn lu_swap_rows<T, B>(mut b: TensorViewMut<'_, T, B, Ix2>, ipiv: &[usize], forward: bool)
where
    T: Clone,
    B: DeviceAPI<T, Raw = Vec<T>>,
{
    let (s0, s1) = (b.layout().stride()[0] as usize, b.layout().stride()[1] as usize);
    let offset = b.layout().offset();
    let nrhs = b.shape()[1];
    let raw = b.raw_mut();
    for i in 0..ipiv.len() {
        let i = if forward { i } else { ipiv.len() - 1 - i };
        let p = ipiv[i];
        if p == i {
            continue;
        }
        for j in 0..nrhs {
            raw.swap(offset + i * s0 + j * s1, offset + p * s0 + j * s1);
        }
    }
}

/// One triangular solve in place on `y` (`c_prefer` or `f_prefer` after
/// conversion): `tri` is taken as it
/// is (one triangle is read), the system selected by `uplo`, `transa` and
/// `diag`. The call order follows `y`, as the `TRSM` builder computes it. An
/// off-order `tri` with the `ConjTrans` step runs as the conjugated `Trans`
/// solve instead — exact, and it saves the conj-transposed `tri` copy the
/// builder would materialize.
fn trsm_in_place<T, B>(
    tri: TensorView<'_, T, B, Ix2>,
    uplo: FlagUpLo,
    transa: FlagTrans,
    diag: FlagDiag,
    mut y: TensorViewMut<'_, T, B, Ix2>,
) -> Result<()>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T> + TRSMDriverAPI<T>,
{
    fn conj_elem<T: BlasFloat>(x: &mut MaybeUninit<T>) {
        unsafe { *x.assume_init_mut() = x.assume_init().conj() };
    }
    let device = y.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    // the TRSM builder picks the call order from b's preference
    let order = get_output_order(&[None, Some((y.c_prefer(), y.f_prefer()))], &[], device.default_order());
    let tri_in_order = match order {
        ColMajor => tri.f_prefer(),
        RowMajor => tri.c_prefer(),
    };
    let step = |transa: FlagTrans, y: TensorViewMut<'_, T, B, Ix2>| -> Result<()> {
        let task =
            || TRSM::default().a(tri).b(TensorReference::from(y)).uplo(uplo).diag(diag).transa(transa).build()?.run();
        device.with_blas_num_threads(nthreads, task)?.clone_to_mut();
        Ok(())
    };
    match transa {
        ConjTrans if !tri_in_order => {
            // Aᴴ x = y as x = conj((Aᵀ)⁻¹ conj(y)); the conjugation is exact
            let mut conj = conj_elem::<T> as fn(&mut MaybeUninit<T>);
            op_muta_func(y.view_mut(), &mut conj)?;
            step(Trans, y.view_mut())?;
            op_muta_func(y.view_mut(), &mut conj)?;
        },
        _ => step(transa, y)?,
    }
    Ok(())
}

/// The row swaps and the two triangular solves of one `lu_solve`, in the
/// storage of the contiguous-per-slice `y` (in `y`'s own storage order).
fn lu_solve_in_place<T, B>(
    l: TensorView<'_, T, B, Ix2>,
    u: TensorView<'_, T, B, Ix2>,
    ipiv: &[usize],
    trans: FlagTrans,
    swaps_first: bool,
    mut y: TensorViewMut<'_, T, B, Ix2>,
) -> Result<()>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    if swaps_first {
        lu_swap_rows(y.view_mut(), ipiv, true);
    }
    if swaps_first {
        trsm_in_place(l, Lower, trans, Unit, y.view_mut())?;
        trsm_in_place(u, Upper, trans, NonUnit, y.view_mut())?;
    } else {
        trsm_in_place(u, Upper, trans, NonUnit, y.view_mut())?;
        trsm_in_place(l, Lower, trans, Unit, y.view_mut())?;
    }
    if !swaps_first {
        lu_swap_rows(y, ipiv, false);
    }
    Ok(())
}

/// Solve from the LU factors of one slice: `l` unit lower triangular and `u`
/// upper triangular (`(N, N)` each, or the two triangles of one packed factor
/// buffer), `ipiv` the 0-based `?GETRF` pivots, `b` the `(N, K)` right-hand
/// side — overwritten in place when mutable and c- or f-prefer, or in a
/// contiguous work buffer written back into `b` when strided. `trans` selects
/// `A x = b`, `Aᵀ x = b` or `Aᴴ x = b`; a singular `U` gives `inf` / `NaN`.
pub fn ref_impl_lu_solve_f<'b, T, B>(
    l: TensorView<'_, T, B, Ix2>,
    u: TensorView<'_, T, B, Ix2>,
    ipiv: &[usize],
    b: TensorReference<'b, T, B, Ix2>,
    trans: FlagTrans,
) -> Result<TensorMutable<'b, T, B, Ix2>>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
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
    let mut y = overwritable_convert(b)?;
    lu_solve_in_place(l, u, ipiv, trans, swaps_first, y.view_mut())?;
    // a mutable off-order b gets the solution written back
    Ok(y.clone_to_mut())
}

/* #endregion */

/* #region ldl */

/// LAPACK `?SYTRF` / `?HETRF` pivot array → the row-swap sequence and the
/// block sizes of `D` (the port of SciPy's `_ldl_sanitize_ipiv`): `swap` is
/// the row-interchange sequence read in block order, `pivots[k]` is the size
/// of the pivot block starting at row `k` (0 marks the second row of a 2x2
/// block). The scan direction is part of the contract because `swap` is read
/// sequentially.
pub fn ldl_sanitize_ipiv(ipiv: &[blas_int], lower: bool) -> Result<(Vec<usize>, Vec<u8>)> {
    let n = ipiv.len();
    let mut swap: Vec<usize> = (0..n).collect();
    let mut pivots = vec![0u8; n];
    let mut skip_2x2 = false;
    // partner-row and block-start offsets; lower scans indices ascending, upper descending
    let (partner, start) = if lower { (1isize, 0isize) } else { (-1isize, -1isize) };
    let step = if lower { 1isize } else { -1isize };
    let mut ind = if lower { 0isize } else { n as isize - 1 };
    for _ in 0..n {
        if skip_2x2 {
            skip_2x2 = false;
        } else {
            let k = ind as usize;
            let cur_val = ipiv[k];
            if cur_val > 0 {
                if cur_val as usize != k + 1 {
                    if cur_val > n as blas_int {
                        return Err(rstsr_error!(
                            InvalidValue,
                            "ldl: invalid pivot array returned by the factorization"
                        ));
                    }
                    // index value != array value: permutation required
                    swap[k] = swap[cur_val as usize - 1];
                }
                pivots[k] = 1;
            } else if cur_val < 0
                && (0..n as isize).contains(&(ind + partner))
                && cur_val == ipiv[(ind + partner) as usize]
            {
                // first row of a 2x2 block; the interchanged rows are (-cur-1, -cur)
                if -cur_val != (ind + 2) as blas_int {
                    if -cur_val > n as blas_int {
                        return Err(rstsr_error!(
                            InvalidValue,
                            "ldl: invalid pivot array returned by the factorization"
                        ));
                    }
                    swap[(ind + partner) as usize] = swap[(-cur_val) as usize - 1];
                }
                pivots[(ind + start) as usize] = 2;
                skip_2x2 = true;
            } else {
                return Err(rstsr_error!(InvalidValue, "ldl: invalid pivot array returned by the factorization"));
            }
        }
        ind += step;
    }
    Ok((swap, pivots))
}

/// SciPy `ldl` of one 2-D slice, written into the pre-zeroed `lu` and `d`
/// (`N`, `N`) and `perm` (`N,`): the compact `?SYTRF` / `?HETRF` output is
/// expanded to the explicit block-diagonal `d` and the permuted unit
/// triangular `lu`, with `A = lu @ d @ luᴴ` (or `luᵀ` for the symmetric
/// form) and `lu[perm, :]` triangular. Returns LAPACK's `info` (`i > 0`:
/// `D(i,i)` is exactly zero, the factors are complete).
#[allow(clippy::too_many_arguments)]
pub fn ref_impl_ldl_into_f<T, B>(
    a: TensorReference<'_, T, B, Ix2>,
    hermitian: bool,
    uplo: FlagUpLo,
    mut lu: TensorMut<'_, T, B, Ix2>,
    mut d: TensorMut<'_, T, B, Ix2>,
    mut perm: TensorMut<'_, usize, B, Ix1>,
) -> Result<usize>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let n = a.shape()[0];
    let device = a.device().clone();
    let nthreads = ref_blas_num_threads(&device);
    let task = || match hermitian {
        // `a` is handed over as-is so an in-order mutable slice is factored
        // in place (a view here would copy and leave the caller's input)
        false => SYTRF::<_, _, false>::default().a(a).uplo(uplo).build()?.run_with_info(),
        true => SYTRF::<_, _, true>::default().a(a).uplo(uplo).build()?.run_with_info(),
    };
    let (ldu, ipiv, info) = device.with_blas_num_threads(nthreads, task)?;
    let lower = uplo == Lower;
    let (swap, pivots) = ldl_sanitize_ipiv(ipiv.raw(), lower)?;
    let ldu_v = ldu.view();

    // diagonal of `d`, unit diagonal of `lu`
    for k in 0..n {
        d[[k, k]] = ldu_v[[k, k]];
        lu[[k, k]] = T::one();
    }
    // strict triangle
    if lower {
        for j in 0..n.saturating_sub(1) {
            lu.i_mut((j + 1..n, j)).assign_f(ldu_v.i((j + 1..n, j)))?;
        }
    } else {
        for i in 0..n.saturating_sub(1) {
            lu.i_mut((i, i + 1..n)).assign_f(ldu_v.i((i, i + 1..n)))?;
        }
    }
    // 2x2 blocks: `d` gets both off-diagonal entries (conjugated for the
    // Hermitian form), `lu` clears the cross entry of the outer factor
    let (r_off, c_off) = if lower { (1usize, 0usize) } else { (0usize, 1usize) };
    let mut blk_i = 0;
    for &p in pivots.iter().filter(|&&p| p != 0) {
        let inc = blk_i + p as usize;
        if p == 2 {
            let v = ldu_v[[blk_i + r_off, blk_i + c_off]];
            d[[blk_i + r_off, blk_i + c_off]] = v;
            d[[blk_i + c_off, blk_i + r_off]] = if hermitian { v.conj() } else { v };
            lu[[blk_i + r_off, blk_i + c_off]] = T::zero();
        }
        blk_i = inc;
    }
    // row interchanges of the outer factor, and the permutation that
    // restores the triangular order (SciPy `_ldl_construct_tri_factor`)
    let mut perm_v: Vec<usize> = (0..n).collect();
    let inds: Vec<usize> = if lower { (0..n).rev().collect() } else { (0..n).collect() };
    for ind in inds {
        let s_ind = swap[ind];
        if s_ind != ind {
            let (col_s, col_e) = match (lower, pivots[ind]) {
                (true, 0) => (ind - 1, n),
                (true, _) => (ind, n),
                (false, 2) => (0, ind + 2),
                (false, _) => (0, ind + 1),
            };
            let offs_a: Vec<usize> =
                IterLayout::new(lu.i((s_ind, col_s..col_e)).layout(), TensorIterOrder::C)?.collect();
            let offs_b: Vec<usize> = IterLayout::new(lu.i((ind, col_s..col_e)).layout(), TensorIterOrder::C)?.collect();
            let raw = lu.raw_mut();
            for (ka, &oa) in offs_a.iter().enumerate() {
                raw.swap(oa, offs_b[ka]);
            }
            perm_v.swap(s_ind, ind);
        }
    }
    // `perm` = argsort of the applied permutation, written through the output view
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by_key(|&i| perm_v[i]);
    let offsets: Vec<usize> = IterLayout::new(perm.layout(), TensorIterOrder::C)?.collect();
    let raw = perm.raw_mut();
    for (dst, &src) in offsets.iter().zip(idx.iter()) {
        raw[*dst] = src;
    }
    Ok(usize::try_from(info).unwrap_or(0))
}

/* #endregion */

#[cfg(test)]
mod tests {
    use super::*;
    use rstsr_blas_traits::threading::with_blas_thread_pin;

    #[test]
    fn lu_pivot_helpers_are_inverse() {
        // SciPy `lu_factor` docstring example, made 0-based
        assert_eq!(lu_ipiv_to_perm(&[2, 2, 3, 3], 4), vec![1, 3, 0, 2]);
        assert_eq!(lu_perm_to_ipiv(&[1, 3, 0, 2]), vec![2, 2, 3, 3]);
        // tall matrix: rows K..M keep their place
        assert_eq!(lu_ipiv_to_perm(&[2, 2, 3], 5), vec![1, 3, 0, 2, 4]);
        assert_eq!(lu_perm_to_ipiv(&[1, 3, 0, 2, 4]), vec![2, 2, 3, 3, 4]);
        assert_eq!(lu_ipiv_to_perm(&[], 3), vec![0, 1, 2]);
        assert_eq!(lu_perm_to_ipiv(&[0, 1, 2]), vec![0, 1, 2]);

        // every valid pivot sequence (`ipiv[i] >= i`) round-trips
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |n: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        for m in [1usize, 2, 3, 5, 8, 13] {
            for n in [1usize, 2, 4, 7] {
                let k = m.min(n);
                let ipiv: Vec<usize> = (0..k).map(|i| i + next(m - i)).collect();
                let perm = lu_ipiv_to_perm(&ipiv, m);
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..m).collect::<Vec<_>>());
                // rows K..M are never pivoted: the tail of the sequence is identity
                let round = lu_perm_to_ipiv(&perm);
                assert_eq!(&round[..k], ipiv.as_slice());
                assert!(round[k..].iter().enumerate().all(|(i, &v)| v == k + i));
            }
        }
    }

    #[test]
    fn ldl_sanitize_ipiv_matches_scipy() {
        // ground truth generated with SciPy 1.18.1 `_ldl_sanitize_ipiv`
        let cases: Vec<(bool, Vec<blas_int>, Vec<usize>, Vec<u8>)> = vec![
            (true, vec![1, 2, 3], vec![0, 1, 2], vec![1, 1, 1]),
            (true, vec![3, 2, 3], vec![2, 1, 2], vec![1, 1, 1]),
            (true, vec![-2, -2, 3], vec![0, 1, 2], vec![2, 0, 1]),
            (true, vec![1, -3, -3, 4], vec![0, 1, 2, 3], vec![1, 2, 0, 1]),
            (true, vec![2, 2, -3, -3], vec![1, 1, 2, 2], vec![1, 1, 2, 0]),
            (false, vec![1, 2, 3], vec![0, 1, 2], vec![1, 1, 1]),
            (false, vec![3, 2, 3], vec![2, 1, 2], vec![1, 1, 1]),
            (false, vec![1, -2, -2], vec![0, 1, 2], vec![1, 2, 0]),
            (false, vec![1, -3, -3, 4], vec![0, 2, 2, 3], vec![1, 2, 0, 1]),
            (false, vec![3, 3, 1, 4], vec![0, 0, 0, 3], vec![1, 1, 1, 1]),
        ];
        for (lower, ipiv, swap, pivots) in cases {
            let (swap_got, pivots_got) = ldl_sanitize_ipiv(&ipiv, lower).unwrap();
            assert_eq!(swap_got, swap, "swap, ipiv {ipiv:?}, lower {lower}");
            assert_eq!(pivots_got, pivots, "pivots, ipiv {ipiv:?}, lower {lower}");
        }
        for bad in [vec![1, -2, 3], vec![1, 2, 0], vec![1, 0, 2], vec![4, 2, 3], vec![-4, -4]] {
            assert!(ldl_sanitize_ipiv(&bad, true).is_err(), "invalid ipiv {bad:?}");
        }
    }
    #[test]
    fn ref_blas_num_threads_honors_pin_without_oversubscribing_rayon() {
        let dev = DeviceCpuRayon::new(4);
        let pool_width = dev.get_pool().current_num_threads();
        assert_eq!(ref_blas_num_threads(&dev), pool_width);
        with_blas_thread_pin(1, || {
            assert_eq!(ref_blas_num_threads(&dev), 1);
            assert_eq!(dev.get_pool().install(|| ref_blas_num_threads(&dev)), 1);
        });
        with_blas_thread_pin(2, || assert_eq!(ref_blas_num_threads(&dev), 2));
        // unpinned inside a rayon worker stays at 1 (no oversubscription)
        assert_eq!(dev.get_pool().install(|| ref_blas_num_threads(&dev)), 1);
        assert_eq!(ref_blas_num_threads(&dev), pool_width);
    }
}
