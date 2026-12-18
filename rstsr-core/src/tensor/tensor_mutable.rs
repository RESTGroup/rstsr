//! Mutable tensor (either owned or mutable reference).

use crate::prelude::{ColMajor, FlagOrder, RowMajor};
use crate::prelude_dev::*;

/// Mutable tensor (either owned or mutable reference).
///
/// This is mostly used for inplace operations as output.
///
/// It is designed similar to `TensorCow`.
/// However, if inplace operation is not convenient because of the layout
/// contiguous not fulfilled, a `ToBeCloned` variant is provided, where an owned
/// tensor with contiguous layout is generated. This is not the same as
/// `TensorCow`, where it only involves ownership conversion, but not layout
/// difference between two tensors. So this is defined as a special type.
pub enum TensorMutable<'a, T, B, D>
where
    B: DeviceRawAPI<T>,
    D: DimAPI,
{
    /// Owned tensor.
    Owned(Tensor<T, B, D>),
    /// Mutable view of borrowed data.
    Mut(TensorMut<'a, T, B, D>),
    /// Mutable view of non-compact data, paired with a pre-allocated compact
    /// owned tensor to gather into when ownership is required.
    ///
    /// The owned tensor is the working buffer: reads and writes go through it,
    /// and [`TensorMutable::clone_to_mut`] writes it back into the mutable view.
    ToBeCloned(TensorMut<'a, T, B, D>, Tensor<T, B, D>),
}

impl<T, B, D> TensorViewAPI for TensorMutable<'_, T, B, D>
where
    D: DimAPI,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view(&self) -> TensorView<'_, T, B, D> {
        match self {
            TensorMutable::Owned(t) => t.view(),
            TensorMutable::Mut(t) => t.view(),
            TensorMutable::ToBeCloned(_, t) => t.view(),
        }
    }
}

impl<T, B, D> TensorViewMutAPI for TensorMutable<'_, T, B, D>
where
    D: DimAPI,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view_mut(&mut self) -> TensorViewMut<'_, T, B, D> {
        match self {
            TensorMutable::Owned(t) => t.view_mut(),
            TensorMutable::Mut(t) => t.view_mut(),
            TensorMutable::ToBeCloned(_, t) => t.view_mut(),
        }
    }
}

impl<T, B, D> TensorIntoOwnedAPI<T, B, D> for TensorMutable<'_, T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
{
    fn into_owned(self) -> Tensor<T, B, D> {
        match self {
            TensorMutable::Owned(t) => t,
            TensorMutable::Mut(t) => t.into_owned(),
            TensorMutable::ToBeCloned(_, t) => t,
        }
    }
}

impl<T, B, D> TensorMutable<'_, T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
{
    /// Write the working buffer of a [`TensorMutable::ToBeCloned`] back into its mutable view.
    ///
    /// The other variants are returned unchanged.
    pub fn clone_to_mut(self) -> Self {
        match self {
            TensorMutable::ToBeCloned(mut arr_view, arr_owned) => {
                arr_view.assign(&arr_owned);
                TensorMutable::Mut(arr_view)
            },
            _ => self,
        }
    }

    /// Reverse the axes of the tensor (see [`into_reverse_axes`]).
    pub fn into_reverse_axes(self) -> Self {
        match self {
            TensorMutable::Owned(t) => TensorMutable::Owned(t.into_reverse_axes()),
            TensorMutable::Mut(t) => TensorMutable::Mut(t.into_reverse_axes()),
            TensorMutable::ToBeCloned(t, t_owned) => {
                TensorMutable::ToBeCloned(t.into_reverse_axes(), t_owned.into_reverse_axes())
            },
        }
    }

    /// Whether the layout prefers the column-major order (see [`TensorAny::f_prefer`]).
    pub fn f_prefer(&self) -> bool {
        self.view().f_prefer()
    }

    /// Whether the layout prefers the row-major order (see [`TensorAny::c_prefer`]).
    pub fn c_prefer(&self) -> bool {
        self.view().c_prefer()
    }

    /// Whether the layout is column-major contiguous (see [`TensorAny::f_contig`]).
    pub fn f_contig(&self) -> bool {
        self.view().f_contig()
    }

    /// Whether the layout is row-major contiguous (see [`TensorAny::c_contig`]).
    pub fn c_contig(&self) -> bool {
        self.view().c_contig()
    }
}

impl<T, B, D> TensorMutable<'_, T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
{
    /// Clone the visible elements into a new owned tensor (see [`TensorAny::to_owned`]).
    pub fn to_owned(&self) -> Tensor<T, B, D> {
        match self {
            TensorMutable::Owned(t) => t.to_owned(),
            TensorMutable::Mut(t) => t.to_owned(),
            TensorMutable::ToBeCloned(_, t) => t.to_owned(),
        }
    }
}

impl<'a, T, B, D> TensorMutable<'a, T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
{
    /// Convert the dimensionality of the tensor (fallible; see [`TensorAny::into_dim_f`]).
    pub fn into_dim_f<D2>(self) -> Result<TensorMutable<'a, T, B, D2>>
    where
        D: DimIntoAPI<D2>,
        D2: DimAPI,
    {
        match self {
            TensorMutable::Owned(t) => Ok(TensorMutable::Owned(t.into_dim_f()?)),
            TensorMutable::Mut(t) => Ok(TensorMutable::Mut(t.into_dim_f()?)),
            TensorMutable::ToBeCloned(t, t_owned) => {
                Ok(TensorMutable::ToBeCloned(t.into_dim_f()?, t_owned.into_dim_f()?))
            },
        }
    }

    /// Convert the dimensionality of the tensor (see [`TensorAny::into_dim`]).
    pub fn into_dim<D2>(self) -> TensorMutable<'a, T, B, D2>
    where
        D: DimIntoAPI<D2>,
        D2: DimAPI,
    {
        self.into_dim_f().rstsr_unwrap()
    }
}

/* #region overwritable_convert */

/// A one-dimensional [`TensorMutable`].
pub type TensorMutable1<'a, T, B> = TensorMutable<'a, T, B, Ix1>;
/// A two-dimensional [`TensorMutable`].
pub type TensorMutable2<'a, T, B> = TensorMutable<'a, T, B, Ix2>;

/// Materialize an owned copy of `tensor` contiguous in `order` without requiring
/// a clonable raw buffer: the visible elements are gathered into a fresh buffer
/// by the device's assignment primitives.
fn overwritable_copy<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, order: FlagOrder) -> Result<Tensor<T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let shape = tensor.shape().clone();
    let layout = match order {
        RowMajor => shape.new_c_contig(None),
        ColMajor => shape.new_f_contig(None),
    };
    let device = tensor.device().clone();
    let (_, idx_max) = layout.bounds_index()?;
    let mut storage_new = device.uninit_impl(idx_max)?;
    device.assign_arbitary_uninit(storage_new.raw_mut(), &layout, tensor.raw(), tensor.layout())?;
    // SAFETY: the fresh layout is dense (no stride holes), so the assignment above
    // initialized every element the `bounds_index` bound allocated
    let storage_new = unsafe { B::assume_init_impl(storage_new)? };
    // SAFETY: `layout` is freshly constructed contiguous (strides valid by
    // construction) and `storage_new` is allocated to exactly that bound
    Ok(unsafe { TensorBase::new_unchecked(storage_new, layout) })
}

/// Convert a tensor argument of an overwriting call to a [`TensorMutable`].
///
/// The BLAS/LAPACK ownership rule: an immutable input is materialized into a
/// fresh contiguous buffer ([`TensorMutable::Owned`]); a mutable input whose
/// layout already matches its preference is written through in place
/// ([`TensorMutable::Mut`]); otherwise a fresh working buffer is prepared and
/// written back by [`TensorMutable::clone_to_mut`]
/// ([`TensorMutable::ToBeCloned`]). Works for any device: the fresh buffers are
/// gathered, never `Raw::clone`d.
pub fn overwritable_convert<T, B, D>(a: TensorReference<'_, T, B, D>) -> Result<TensorMutable<'_, T, B, D>>
where
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>,
    D: DimAPI,
{
    let order = match (a.f_prefer(), a.c_prefer()) {
        (true, false) => ColMajor,
        (false, true) => RowMajor,
        _ => a.device().default_order(),
    };
    overwritable_convert_with_order(a, order)
}

/// [`overwritable_convert`] with an explicit call order (the caller has already
/// voted the order for the whole call).
pub fn overwritable_convert_with_order<T, B, D>(
    a: TensorReference<'_, T, B, D>,
    order: FlagOrder,
) -> Result<TensorMutable<'_, T, B, D>>
where
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>,
    D: DimAPI,
{
    let a = if a.is_ref() {
        TensorMutable::Owned(overwritable_copy(&TensorView::from(a), order)?)
    } else {
        let a = TensorMut::from(a);
        if (order == ColMajor && a.f_prefer()) || (order == RowMajor && a.c_prefer()) {
            TensorMutable::Mut(a)
        } else {
            let a_buffer = overwritable_copy(&a, order)?;
            TensorMutable::ToBeCloned(a, a_buffer)
        }
    };
    Ok(a)
}

/* #endregion */

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    fn asarray_c(device: &DeviceCpuSerial) -> Tensor<f64, DeviceCpuSerial, Ix2> {
        rt::asarray(((0..12).map(|i| i as f64).collect::<Vec<_>>(), [3, 4].c(), device)).into_dim::<Ix2>()
    }

    #[test]
    fn test_overwritable_convert_view_is_fresh_owned() {
        let device = DeviceCpuSerial::default();
        let a = asarray_c(&device);
        let m = overwritable_convert(TensorReference::from(a.view())).unwrap();
        let b = match m {
            TensorMutable::Owned(t) => t,
            _ => panic!("expected Owned for an immutable input"),
        };
        assert_eq!(b[[2, 3]], 11.0);
        assert!(!core::ptr::eq(a.as_ptr(), b.as_ptr()));
    }

    #[test]
    fn test_overwritable_convert_mut_contig_in_place() {
        let device = DeviceCpuSerial::default();
        let mut a = asarray_c(&device);
        let m = overwritable_convert(TensorReference::from(a.view_mut())).unwrap();
        match m {
            TensorMutable::Mut(_) => {},
            _ => panic!("expected in-place Mut for a contiguous mutable input"),
        }
    }

    #[test]
    fn test_overwritable_convert_mut_strided_writeback() {
        let device = DeviceCpuSerial::default();
        let mut a = asarray_c(&device);
        let mut vm = a.view_mut();
        let s = vm.i_mut((.., slice!(None, None, 2)));
        let m = overwritable_convert(TensorReference::from(s)).unwrap();
        let (view, mut work) = match m {
            TensorMutable::ToBeCloned(v, w) => (v, w),
            _ => panic!("expected ToBeCloned for a strided mutable input"),
        };
        assert_eq!(work[[1, 1]], 6.0); // v[i, j] = a[i, 2 j] = 4 i + 2 j
        work[[0, 1]] = -1.0;
        let m = TensorMutable::ToBeCloned(view, work).clone_to_mut();
        match m {
            TensorMutable::Mut(_) => {},
            _ => panic!("expected Mut after clone_to_mut"),
        }
        // the working buffer was written back into `a`'s strided columns
        assert_eq!(a[[0, 2]], -1.0);
        assert_eq!(a[[1, 2]], 6.0);
    }
}
