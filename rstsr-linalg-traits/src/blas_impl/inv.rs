use crate::DeviceBLAS;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;

/// n-dim `inv`: invert every matrix slice of the stack (the two matrix
/// axes are the last two shape axes under a row-major device, the first two
/// under a column-major one; the rest is the batch).
///
/// An immutable input is inverted into a fresh contiguous buffer. A mutable
/// input is converted per matrix slice in the slice's own preference: a
/// c-/f-prefer slice is inverted in place, and a non-contiguous slice is
/// inverted in a per-slice work buffer written back.
pub fn blas_impl_inv_f<T>(a: TensorReference<'_, T, DeviceBLAS, IxD>) -> Result<TensorMutable<'_, T, DeviceBLAS, IxD>>
where
    T: BlasFloat,
    DeviceBLAS: LapackDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(
        inner_shape[0],
        inner_shape[1],
        InvalidLayout,
        "inv: the matrix must be square, got {}x{}",
        inner_shape[0],
        inner_shape[1]
    )?;

    let mut converted =
        if a.is_ref() { overwritable_convert_with_order(a, order)? } else { TensorMutable::Mut(TensorMut::from(a)) };
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    check_mutable_batch_stack(&converted_stack)?;

    let nthreads = ref_blas_num_threads(&device);
    let task = || -> Result<()> {
        for i in 0..stack.len() {
            let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
            let mut conv = overwritable_convert(slice.into())?;
            let result = ref_impl_inv_f(conv.view_mut().into())?;
            result.clone_to_mut();
            conv.clone_to_mut();
        }
        Ok(())
    };
    device.with_blas_num_threads(nthreads, task)?;
    Ok(converted)
}

#[duplicate_item(
    ImplType                          Tr                               ;
   [T, D, R: DataAPI<Data = Vec<T>>] [&TensorAny<R, T, DeviceBLAS, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceBLAS, D>];
)]
impl<ImplType> InvAPI<DeviceBLAS> for Tr
where
    T: BlasFloat,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T>,
{
    type Out = Tensor<T, DeviceBLAS, D>;
    fn inv_f(self) -> Result<Self::Out> {
        Ok(blas_impl_inv_f(self.view().to_dyn().into())?.into_owned().into_dim::<D>())
    }
}

#[duplicate_item(
    ImplType   Tr                              ;
   ['a, T, D] [TensorMut<'a, T, DeviceBLAS, D>];
   [    T, D] [Tensor<T, DeviceBLAS, D>       ];
)]
impl<ImplType> InvAPI<DeviceBLAS> for Tr
where
    T: BlasFloat,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T>,
{
    type Out = Tr;
    fn inv_f(self) -> Result<Self::Out> {
        let mut a = self;
        let result = blas_impl_inv_f(a.view_mut().into_dim::<IxD>().into())?;
        result.clone_to_mut();
        Ok(a)
    }
}
