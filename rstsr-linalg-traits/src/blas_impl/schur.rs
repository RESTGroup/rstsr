//! n-dim `schur` on the BLAS device: the Schur decomposition `A = Z T Zᴴ` of
//! every matrix slice of the stack (`?GEES`, unsorted).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. For a real input the form is the real Schur form (`T` upper
//! quasi-triangular with standardized 2x2 blocks for the complex-conjugate
//! pairs, `Z` orthogonal, `A = Z T Zᵀ`); for a complex input it is the
//! complex Schur form (`T` upper triangular, `Z` unitary) — SciPy's default
//! `output` and `sort = None`. Both outputs keep the batch shape and the
//! dtype of `a`.
//!
//! The result is [`SchurResult`] with `sdim = None` (no form sorts); it
//! destructures as `(t, z)`. The eigenvalues are not returned: a 1x1 block of
//! `T` holds its eigenvalue on the diagonal, and a 2x2 block of a real form
//! holds a complex-conjugate pair that is not on the diagonal of that block.
//!
//! The input is consumed as scratch: an in-order owned or mutable input is
//! destroyed by the per-slice factorization (`GEES` overwrites it); an
//! immutable or off-order input is only read (the outputs are fresh). This
//! is SciPy's `overwrite_a`: `True` ↔ an owned / mutable input, `False` ↔ a
//! view or reference. Zero-size slices are synthesized without a driver
//! call. An input with fewer than two axes or a non-square slice is an
//! `InvalidLayout` error.
//!
//! Overloads: `schur(a)`, where `a` is `&TensorAny`, `TensorView`, `Tensor`
//! or `TensorMut`.
//!
//! See also [`qr`](crate::linalg_auto_impl::qr) for a two-output factorization.

use crate::DeviceBLAS;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;

/// Device-facing entry of the n-dim `schur`; see the module documentation for
/// the shapes, the real / complex forms and the input policy.
#[allow(clippy::type_complexity)]
pub fn blas_impl_schur_f<T>(
    a: TensorReference<'_, T, DeviceBLAS, IxD>,
) -> Result<(Tensor<T, DeviceBLAS, IxD>, Tensor<T, DeviceBLAS, IxD>)>
where
    T: BlasFloat,
    DeviceBLAS: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    let [n, m] = [inner_shape[0], inner_shape[1]];
    rstsr_assert_eq!(n, m, InvalidLayout, "schur: the matrix must be square, got {n}x{m}")?;

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let mut t: Tensor<T, DeviceBLAS, IxD> = zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?;
    let mut z: Tensor<T, DeviceBLAS, IxD> = zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?;
    let t_stack = StackLayout::new(t.layout(), 2, order)?;
    let z_stack = StackLayout::new(z.layout(), 2, order)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let (t_i, z_i) = ref_impl_schur_simple_f(TensorReference::from(slice))?;
        let mut t_slice = stack_slice_at_mut(t.view_mut(), &t_stack, i)?.into_dim::<Ix2>();
        t_slice.assign_f(t_i)?;
        let mut z_slice = stack_slice_at_mut(z.view_mut(), &z_stack, i)?.into_dim::<Ix2>();
        z_slice.assign_f(z_i)?;
    }
    Ok((t, z))
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                          ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                          ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                          ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> SchurAPI<DeviceBLAS> for Tr
where
    T: BlasFloat,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T>,
{
    type Out = SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>, Option<usize>>;
    // the owned row never mutates `a`
    #[allow(unused_mut)]
    fn schur_f(self) -> Result<Self::Out> {
        let mut a = self;
        let (t, z) = blas_impl_schur_f(ToRef)?;
        Ok(SchurResult { t: t.into_dim::<D>(), z: z.into_dim::<D>(), sdim: None })
    }
}

/* #endregion */
