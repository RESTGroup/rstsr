//! n-dim `eigh` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::eigh` (the CPU entry cannot be shared: it
//! is bound on `LapackDriverAPI`). A failed slice is NaN-filled in both the
//! eigenvalues and the eigenvectors and recorded ([`crate::linalg::poisoned`]);
//! under the `linalg_check_info` flag the call raises the eigensolver error as
//! the CPU does.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eigh::sygvd::CusolverSygvdScalar;
use crate::dtype::CudaDType;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::linalg::util::check_mutable_batch_stack;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{EighAPI, EighArgs, EighArgs_, EighResult};

/// n-dim `eigh` (standard form): the eigenvalues and eigenvectors of every
/// symmetric/Hermitian matrix slice of the stack (the two matrix axes are the
/// last two shape axes under a row-major device, the first two under a
/// column-major one; the rest is the batch).
///
/// An immutable input is factored into a fresh contiguous buffer (which
/// becomes the eigenvectors). A mutable input is converted per slice in the
/// slice's own preference: a c-/f-prefer slice receives the eigenvectors in
/// place, and a non-contiguous slice uses a per-slice work buffer written back.
#[allow(clippy::type_complexity)]
pub fn blas_impl_eigh_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    uplo: FlagUpLo,
) -> Result<(Tensor<T::Real, DeviceCuda, IxD>, TensorMutable<'_, T, DeviceCuda, IxD>)>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(
        inner_shape[0],
        inner_shape[1],
        InvalidLayout,
        "eigh: the matrix must be square, got {}x{}",
        inner_shape[0],
        inner_shape[1]
    )?;

    let mut converted =
        if a.is_ref() { overwritable_convert_with_order(a, order)? } else { TensorMutable::Mut(TensorMut::from(a)) };
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    check_mutable_batch_stack(&converted_stack)?;
    let mut w: Tensor<T::Real, DeviceCuda, IxD> =
        zeros_f((stack_shape(stack.batch_shape(), &[inner_shape[0]], order), &device))?;
    let w_stack = StackLayout::new(w.layout(), 1, order)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let mut conv = overwritable_convert(slice.into())?;
        let eigh_args = EighArgs::default().a(TensorReference::from(conv.view_mut())).uplo(uplo).build()?;
        // a failed slice is reported by its stack index
        let (w_i, v_i) = with_slice_index(i, || ref_impl_eigh_simple_f(eigh_args))?;
        let mut w_slice = stack_slice_at_mut(w.view_mut(), &w_stack, i)?.into_dim::<Ix1>();
        w_slice.assign_f(w_i)?;
        v_i.unwrap().clone_to_mut();
        conv.clone_to_mut();
    }
    Ok((w, converted))
}

/// n-dim generalized `eigh`: solve `a v = λ b v` for a stack of `(M, M)`
/// symmetric/Hermitian `a` and positive-definite `b` (the two matrix axes are
/// the last two shape axes under a row-major device, the first two under a
/// column-major one); the batch dims of `a` and `b` broadcast against each
/// other. Both inputs are read-only; the results are freshly allocated.
#[allow(clippy::type_complexity)]
pub fn blas_impl_eigh_generalized_f<T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
    b: TensorView<'_, T, DeviceCuda, IxD>,
    uplo: FlagUpLo,
    itype: i32,
) -> Result<(Tensor<T::Real, DeviceCuda, IxD>, Tensor<T, DeviceCuda, IxD>)>
where
    T: CusolverSygvdScalar,
{
    rstsr_pattern!(itype, 1..=3, InvalidValue, "eigh: only eig_type = 1, 2, or 3 allowed.")?;
    rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;

    let device = a.device().clone();
    let order = device.default_order();
    let a_stack = StackLayout::new(a.layout(), 2, order)?;
    let b_stack = StackLayout::new(b.layout(), 2, order)?;
    let inner_a = a_stack.inner_shape();
    let inner_b = b_stack.inner_shape();
    rstsr_assert_eq!(
        inner_a[0],
        inner_a[1],
        InvalidLayout,
        "eigh: matrix a must be square, got {}x{}",
        inner_a[0],
        inner_a[1]
    )?;
    rstsr_assert_eq!(
        &inner_a,
        &inner_b,
        InvalidLayout,
        "eigh: a and b must share the matrix shape, got {:?} vs {:?}",
        inner_a,
        inner_b
    )?;

    let batch_out = broadcast_shapes_f(&[a_stack.batch_shape().to_vec(), b_stack.batch_shape().to_vec()], order)?;
    let n_batch = batch_out.iter().product::<usize>();
    let full = stack_shape(&batch_out, inner_a, order);
    let a_full = a.broadcast_to(full.clone());
    let b_full = b.broadcast_to(full);
    let a_full_stack = StackLayout::new(a_full.layout(), 2, order)?;
    let b_full_stack = StackLayout::new(b_full.layout(), 2, order)?;

    let m = inner_a[0];
    let mut w: Tensor<T::Real, DeviceCuda, IxD> = zeros_f((stack_shape(&batch_out, &[m], order), &device))?;
    let mut v: Tensor<T, DeviceCuda, IxD> = zeros_f((stack_shape(&batch_out, inner_a, order), &device))?;
    let w_stack = StackLayout::new(w.layout(), 1, order)?;
    let v_stack = StackLayout::new(v.layout(), 2, order)?;

    for i in 0..n_batch {
        let a_slice = stack_slice_at(a_full.view(), &a_full_stack, i)?.into_dim::<Ix2>();
        let b_slice = stack_slice_at(b_full.view(), &b_full_stack, i)?.into_dim::<Ix2>();
        let eigh_args = EighArgs::default().a(a_slice).b(b_slice).uplo(uplo).eig_type(itype).build()?;
        // a failed slice is reported by its stack index
        let (w_i, v_i) = with_slice_index(i, || ref_impl_eigh_generalized_f(eigh_args))?;
        let mut w_slice = stack_slice_at_mut(w.view_mut(), &w_stack, i)?.into_dim::<Ix1>();
        w_slice.assign_f(w_i)?;
        let mut v_slice = stack_slice_at_mut(v.view_mut(), &v_stack, i)?.into_dim::<Ix2>();
        v_slice.assign_f(v_i.unwrap().into_owned())?;
    }
    Ok((w, v))
}

/* #region simple eigh */

#[duplicate_item(
    ImplType                          Tr                               ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> EighAPI<DeviceCuda> for (Tr, FlagUpLo)
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let (a, uplo) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let (w, v) = blas_impl_eigh_f(a_dyn.into(), uplo)?;
        Ok(EighResult { eigenvalues: w.into_dim::<D::SmallerOne>(), eigenvectors: v.into_owned().into_dim::<D>() })
    }
}

#[duplicate_item(
    ImplType                          Tr                               ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> EighAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let a = self;
        let uplo = match a.device().default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        };
        EighAPI::<DeviceCuda>::eigh_f((a, uplo))
    }
}

#[duplicate_item(
    ImplType   Tr                              ;
   ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
   [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> EighAPI<DeviceCuda> for (Tr, FlagUpLo)
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tr>;
    fn eigh_f(self) -> Result<Self::Out> {
        let (mut a, uplo) = self;
        let (w, v) = blas_impl_eigh_f(a.view_mut().into_dim::<IxD>().into(), uplo)?;
        v.clone_to_mut();
        return Ok(EighResult { eigenvalues: w.into_dim::<D::SmallerOne>(), eigenvectors: a });
    }
}

#[duplicate_item(
    ImplType   Tr                              ;
   ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
   [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> EighAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tr>;
    fn eigh_f(self) -> Result<Self::Out> {
        let a = self;
        let uplo = match a.device().default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        };
        EighAPI::<DeviceCuda>::eigh_f((a, uplo))
    }
}

/* #endregion */

/* #region general eigh */

#[duplicate_item(
    ImplType                                                       TrA                                TrB                              ;
   [T, D, Ra: DataAPI<Data = CudaBuffer<T>>, Rb: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<Ra, T, DeviceCuda, D>] [&TensorAny<Rb, T, DeviceCuda, D>];
   [T, D, R: DataAPI<Data = CudaBuffer<T>>                             ] [&TensorAny<R, T, DeviceCuda, D> ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D, R: DataAPI<Data = CudaBuffer<T>>                             ] [TensorView<'_, T, DeviceCuda, D>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D,                                                       ] [TensorView<'_, T, DeviceCuda, D>] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> EighAPI<DeviceCuda> for (TrA, TrB, FlagUpLo, i32)
where
    T: CusolverSygvdScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let (a, b, uplo, eig_type) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_view = b.view();
        let b_dyn = b_view.to_dyn();
        let (vals, vecs) = blas_impl_eigh_generalized_f(a_dyn, b_dyn, uplo, eig_type)?;
        let vals = vals.into_dim::<D::SmallerOne>();
        let vecs = vecs.into_dim::<D>();
        return Ok(EighResult { eigenvalues: vals, eigenvectors: vecs });
    }
}

#[duplicate_item(
    ImplType                                                       TrA                                TrB                              ;
   [T, D, Ra: DataAPI<Data = CudaBuffer<T>>, Rb: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<Ra, T, DeviceCuda, D>] [&TensorAny<Rb, T, DeviceCuda, D>];
   [T, D, R: DataAPI<Data = CudaBuffer<T>>                             ] [&TensorAny<R, T, DeviceCuda, D> ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D, R: DataAPI<Data = CudaBuffer<T>>                             ] [TensorView<'_, T, DeviceCuda, D>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D,                                                       ] [TensorView<'_, T, DeviceCuda, D>] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> EighAPI<DeviceCuda> for (TrA, TrB, FlagUpLo)
where
    T: CusolverSygvdScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let (a, b, uplo) = self;
        EighAPI::<DeviceCuda>::eigh_f((a, b, uplo, 1))
    }
}

#[duplicate_item(
    ImplType                                                       TrA                                TrB                              ;
   [T, D, Ra: DataAPI<Data = CudaBuffer<T>>, Rb: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<Ra, T, DeviceCuda, D>] [&TensorAny<Rb, T, DeviceCuda, D>];
   [T, D, R: DataAPI<Data = CudaBuffer<T>>                             ] [&TensorAny<R, T, DeviceCuda, D> ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D,                                                       ] [TensorView<'_, T, DeviceCuda, D>] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> EighAPI<DeviceCuda> for (TrA, TrB)
where
    T: CusolverSygvdScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let (a, b) = self;
        let uplo = match a.device().default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        };
        EighAPI::<DeviceCuda>::eigh_f((a, b, uplo, 1))
    }
}

/* #endregion */

/* #region EighArgs implementation */

impl<'a, 'b, T> EighAPI<DeviceCuda> for EighArgs<'a, 'b, DeviceCuda, T>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar + CusolverSygvdScalar,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, Ix1>, TensorMutable<'a, T, DeviceCuda, Ix2>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let args = self.build()?;
        rstsr_assert!(!args.eigvals_only, InvalidValue, "Eigh only supports eigvals_only = false.")?;
        let (vals, vecs) = ref_impl_eigh_f(args)?;
        Ok(EighResult { eigenvalues: vals, eigenvectors: vecs.unwrap() })
    }
}

impl<'a, 'b, T> EighAPI<DeviceCuda> for EighArgs_<'a, 'b, DeviceCuda, T>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar + CusolverSygvdScalar,
{
    type Out = EighResult<Tensor<T::Real, DeviceCuda, Ix1>, TensorMutable<'a, T, DeviceCuda, Ix2>>;
    fn eigh_f(self) -> Result<Self::Out> {
        let args = self;
        rstsr_assert!(!args.eigvals_only, InvalidValue, "Eigh only supports eigvals_only = false.")?;
        let (vals, vecs) = ref_impl_eigh_f(args)?;
        Ok(EighResult { eigenvalues: vals, eigenvectors: vecs.unwrap() })
    }
}

/* #endregion */
