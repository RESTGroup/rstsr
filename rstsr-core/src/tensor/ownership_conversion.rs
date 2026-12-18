//! Ownership conversions between tensor kinds: views ([`TensorAny::view`],
//! [`TensorAny::view_mut`]), owned ([`TensorAny::into_owned`]), shared
//! ([`TensorAny::into_shared`]), copy-on-write ([`TensorAny::into_cow`]), and
//! scalar, host-vector, and raw-buffer extraction ([`TensorAny::to_scalar`],
//! [`TensorAny::to_vec`], [`TensorAny::to_raw`]).
//!
//! Whether an element is copied depends on the representation of the input and
//! on whether the layout covers the whole storage: a conversion that keeps the
//! layout moves or clones the entire buffer, while [`TensorAny::into_owned`],
//! [`TensorAny::into_shared`], and [`TensorAny::to_owned`] gather only the
//! visible elements when the layout does not cover the storage.

use crate::prelude_dev::*;

/* #region basic conversion */

/// Methods for tensor ownership conversion.
impl<R, T, B, D> TensorAny<R, T, B, D>
where
    D: DimAPI,
    B: DeviceAPI<T>,
    R: DataAPI<Data = B::Raw>,
{
    /// Get an immutable view of the tensor.
    ///
    /// The view shares the underlying data: reading through it always reflects
    /// the original tensor, and no data is copied. This is the cheapest way to
    /// pass a tensor to functions that only read it.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - [`TensorView<'_, T, B, D>`][`TensorView`]: a view sharing the data.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let view = a.view();
    /// println!("{view}");
    /// // [[ 0 1 2]
    /// //  [ 3 4 5]]
    /// # assert_eq!(format!("{view}"), "[[ 0 1 2]\n [ 3 4 5]]");
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::view_mut`]: mutable view.
    /// - [`TensorAny::to_owned`]: independent copy of the visible elements.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorViewAPI::view`]: trait form accepting `&Tensor` and views.
    pub fn view(&self) -> TensorView<'_, T, B, D> {
        let layout = self.layout().clone();
        let data = self.data().as_ref();
        let storage = Storage::new(data, self.device().clone());
        // SAFETY: storage and layout are carried over unchanged from the validated
        // tensor; only the data wrapper changes (borrow).
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }

    /// Get a mutable view of the tensor.
    ///
    /// Writes through the view directly modify the original tensor. For an
    /// owned tensor or a mutable view no data is copied; for a shared
    /// [`TensorArc`] the buffer is detached first (copy-on-write), so the other
    /// handles keep their own copy.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - [`TensorMut<'_, T, B, D>`][`TensorMut`]: a mutable view sharing the data.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let mut a: Tensor<i32, _> = rt::arange((6, &device)).into_shape([2, 3]);
    /// let mut v = a.view_mut();
    /// v += 10;
    /// drop(v);
    /// println!("{a}");
    /// // [[ 10 11 12]
    /// //  [ 13 14 15]]
    /// # assert_eq!(format!("{a}"), "[[ 10 11 12]\n [ 13 14 15]]");
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::view`]: immutable view.
    /// - [`slice_mut`](crate::tensor::indexing::slice_mut()): mutable view of a subsection.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorViewMutAPI::view_mut`]: trait form accepting `&mut Tensor`.
    pub fn view_mut(&mut self) -> TensorMut<'_, T, B, D>
    where
        R: DataMutAPI,
    {
        let device = self.device().clone();
        let layout = self.layout().clone();
        let data = self.data_mut().as_mut();
        let storage = Storage::new(data, device);
        // SAFETY: storage and layout are carried over unchanged from the validated
        // tensor; only the data wrapper changes (exclusive borrow).
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }

    /// Convert the tensor into copy-on-write.
    ///
    /// An owned tensor keeps its buffer and a view becomes a view-backed
    /// [`TensorCow`], both without copying. A shared [`TensorArc`] is converted
    /// to an owned copy-on-write tensor first, which clones the buffer when the
    /// reference count is not one.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - [`TensorCow<'a, T, B, D>`][`TensorCow`]: copy-on-write tensor.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device));
    /// let cow = a.into_cow();
    /// println!("{cow}");
    /// // [ 0 1 2 3 4 5]
    /// # assert_eq!(format!("{cow}"), "[ 0 1 2 3 4 5]");
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`reshape`]/[`to_shape`]: conditional-copy conversions returning [`TensorCow`].
    pub fn into_cow<'a>(self) -> TensorCow<'a, T, B, D>
    where
        R: DataIntoCowAPI<'a>,
    {
        let (storage, layout) = self.into_raw_parts();
        let (data, device) = storage.into_raw_parts();
        let storage = Storage::new(data.into_cow(), device);
        // SAFETY: same storage and layout as the validated input; only the ownership
        // wrapper changes (`into_cow`).
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }

    /// Convert the tensor into an owned tensor, keeping the layout unchanged.
    ///
    /// The whole underlying buffer is moved if possible, or fully cloned; the
    /// visible layout is never re-gathered.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # See also
    ///
    /// [`TensorAny::into_owned`] additionally handles layouts that do not cover
    /// the whole storage by gathering the visible elements. Prefer this
    /// function when the original layout must survive; prefer
    /// [`TensorAny::into_owned`] when the memory bulk is large but the visible
    /// tensor is small.
    pub fn into_owned_keep_layout(self) -> Tensor<T, B, D>
    where
        R::Data: Clone,
        R: DataCloneAPI,
    {
        let (storage, layout) = self.into_raw_parts();
        let (data, device) = storage.into_raw_parts();
        let storage = Storage::new(data.into_owned(), device);
        // SAFETY: same storage and layout as the validated input; only the ownership
        // wrapper changes (`into_owned`).
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }

    /// Convert the tensor into a shared ([`TensorArc`]) tensor, keeping the
    /// layout unchanged.
    ///
    /// The whole underlying buffer is moved if possible, or fully cloned; the
    /// visible layout is never re-gathered.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # See also
    ///
    /// [`TensorAny::into_shared`] additionally handles layouts that do not cover
    /// the whole storage by gathering the visible elements. Prefer this
    /// function when the original layout must survive; prefer
    /// [`TensorAny::into_shared`] when the memory bulk is large but the visible
    /// tensor is small.
    pub fn into_shared_keep_layout(self) -> TensorArc<T, B, D>
    where
        R::Data: Clone,
        R: DataCloneAPI,
    {
        let (storage, layout) = self.into_raw_parts();
        let (data, device) = storage.into_raw_parts();
        let storage = Storage::new(data.into_shared(), device);
        // SAFETY: same storage and layout as the validated input; only the ownership
        // wrapper changes (`into_shared`).
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    R::Data: Clone,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
{
    /// Convert the tensor into an owned tensor.
    ///
    /// If the layout covers the whole underlying storage, the layout is
    /// preserved and the storage is moved when the input owns it uniquely, or
    /// cloned when the input only borrows it (a view, a shared [`TensorArc`],
    /// ...). Otherwise the visible elements are gathered (in
    /// [`TensorIterOrder::K`] arrangement) into a fresh owned tensor. In both
    /// cases the returned tensor owns its data and the logical content is
    /// unchanged.
    ///
    /// Coverage is a property of the layout bounds, not of contiguity: a
    /// transposed or negative-stride layout that addresses every stored element
    /// covers the storage and is preserved as it is.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - [`Tensor<T, B, D>`][`Tensor`]: owned tensor with the same logical content.
    ///
    /// # Examples
    ///
    /// A sliced (non-compact) view is gathered into a fresh owned tensor:
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((24, &device)).into_shape([2, 3, 4]);
    /// let v = a.into_slice((.., .., 0..2));
    /// let o = v.into_owned();
    /// println!("{o}");
    /// // [[[ 0 1]
    /// //   [ 4 5]
    /// //   [ 8 9]]
    /// //
    /// //  [[ 12 13]
    /// //   [ 16 17]
    /// //   [ 20 21]]]
    /// # assert_eq!(format!("{o}"), "[[[ 0 1]\n  [ 4 5]\n  [ 8 9]]\n\n [[ 12 13]\n  [ 16 17]\n  [ 20 21]]]");
    /// ```
    ///
    /// # Panics
    ///
    /// - Panics if the layout is invalid (out-of-bound bounds).
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::to_owned`]: same result from a borrowed tensor.
    /// - [`TensorAny::into_owned_keep_layout`]: move or clone the whole buffer without gathering.
    /// - [`TensorAny::into_shared`]: shared ownership instead of owned.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorIntoOwnedAPI::into_owned`]: trait form.
    pub fn into_owned(self) -> Tensor<T, B, D> {
        let (idx_min, idx_max) = self.layout().bounds_index().rstsr_unwrap();
        if idx_min == 0 && idx_max == self.storage().len() && idx_max == self.layout().size() {
            return self.into_owned_keep_layout();
        } else {
            return asarray((&self, TensorIterOrder::K));
        }
    }

    /// Convert the tensor into a shared ([`TensorArc`]) tensor.
    ///
    /// When the layout covers the whole storage, the layout is preserved and
    /// the buffer is moved (for an owning input), cloned (for a borrowed
    /// input), or kept as it is (for a [`TensorArc`]); otherwise the visible
    /// elements are gathered into a fresh buffer first (see
    /// [`TensorAny::into_owned`] for the same move-or-gather semantics). A later
    /// mutable view of shared data detaches the buffer (copy-on-write).
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - [`TensorArc<T, B, D>`][`TensorArc`]: shared-ownership tensor.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device));
    /// let shared = a.into_shared();
    /// let v1 = shared.view();
    /// println!("{v1}");
    /// // [ 0 1 2 3 4 5]
    /// # assert_eq!(format!("{v1}"), "[ 0 1 2 3 4 5]");
    /// ```
    ///
    /// # Panics
    ///
    /// - Panics if the layout is invalid (out-of-bound bounds).
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::into_owned`]: owned instead of shared.
    /// - [`TensorAny::into_shared_keep_layout`]: move or clone the whole buffer without gathering.
    pub fn into_shared(self) -> TensorArc<T, B, D> {
        let (idx_min, idx_max) = self.layout().bounds_index().rstsr_unwrap();
        if idx_min == 0 && idx_max == self.storage().len() && idx_max == self.layout().size() {
            return self.into_shared_keep_layout();
        } else {
            return asarray((&self, TensorIterOrder::K)).into_shared();
        }
    }

    /// Create an independent owned copy of the tensor.
    ///
    /// The original tensor is only borrowed, so the result always owns a copy.
    /// When the layout covers the whole storage, the layout is preserved and
    /// the whole buffer is cloned; otherwise the visible elements are gathered
    /// (in [`TensorIterOrder::K`] arrangement) into a fresh owned tensor.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - [`Tensor<T, B, D>`][`Tensor`]: independent owned copy.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let b = a.to_owned();
    /// println!("{b}");
    /// // [[ 0 1 2]
    /// //  [ 3 4 5]]
    /// # assert_eq!(format!("{b}"), "[[ 0 1 2]\n [ 3 4 5]]");
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::into_owned`]: consuming form (may move instead of copy).
    /// - [`Clone`]: `Tensor` implements `Clone` by this operation.
    pub fn to_owned(&self) -> Tensor<T, B, D> {
        self.view().into_owned()
    }
}

impl<T, B, D> Clone for Tensor<T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
{
    fn clone(&self) -> Self {
        self.to_owned()
    }
}

impl<T, B, D> Clone for TensorCow<'_, T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
{
    fn clone(&self) -> Self {
        let tsr_owned = self.to_owned();
        let (storage, layout) = tsr_owned.into_raw_parts();
        let (data, device) = storage.into_raw_parts();
        let data = data.into_cow();
        let storage = Storage::new(data, device);
        // SAFETY: the cloned tensor's (validated) storage and layout are re-wrapped
        // as `TensorCow`.
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }
}

/// Cloning shares the buffer (zero-copy on data): the reference count of the
/// underlying arc is bumped and the layout is cloned.
///
/// A clone behaves as an independent value: mutating either handle while the
/// buffer is shared copies the buffer first (copy-on-write).
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((6, &device)).into_shared();
/// let b = a.clone();
/// // zero-copy: both handles point at the same buffer
/// assert_eq!(a.raw().as_ptr(), b.raw().as_ptr());
/// assert_eq!(a.data().strong_count(), 2);
/// ```
impl<T, B, D> Clone for TensorArc<T, B, D>
where
    B: DeviceAPI<T>,
    D: DimAPI,
{
    fn clone(&self) -> Self {
        let storage = Storage::new(self.storage().data().clone(), self.storage().device().clone());
        // SAFETY: the clone shares the same (already validated) buffer and layout.
        unsafe { TensorBase::new_unchecked(storage, self.layout().clone()) }
    }
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw> + DataForceMutAPI<B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// # Safety
    ///
    /// The returned [`TensorMut`] aliases the data of `self` behind a shared
    /// reference. The caller must guarantee unique access: while the returned
    /// mutable view is alive, no other reference (shared or mutable) to the
    /// same data may be used; violating this is an aliasing violation
    /// (undefined behavior).
    pub unsafe fn force_mut(&self) -> TensorMut<'_, T, B, D> {
        let layout = self.layout().clone();
        let data = self.data().force_mut();
        let storage = Storage::new(data, self.device().clone());
        TensorBase::new_unchecked(storage, layout)
    }
}

/* #endregion */

/* #region to_raw */

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    /// Copy the elements of a one-dimensional tensor into a raw buffer (fallible).
    ///
    /// See also [`TensorAny::to_raw`].
    pub fn to_raw_f(&self) -> Result<<B as DeviceRawAPI<T>>::Raw> {
        rstsr_assert_eq!(self.ndim(), 1, InvalidLayout, "to_raw currently only support 1-D tensor")?;
        let device = self.device();
        let layout = self.layout().to_dim::<Ix1>()?;
        let size = layout.size();
        let mut new_storage = device.uninit_impl(size)?;
        device.assign_uninit(new_storage.raw_mut(), &[size].c(), self.raw(), &layout)?;
        // SAFETY: `assign_uninit` above gathered every element of the `[size]`
        // contiguous layout into the fresh storage.
        let storage = unsafe { B::assume_init_impl(new_storage) }?;
        let (data, _) = storage.into_raw_parts();
        Ok(data.into_raw())
    }

    /// Copy the elements of a one-dimensional tensor into a raw buffer
    /// (`Vec<T>` for CPU devices).
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - `<B as DeviceRawAPI<T>>::Raw`: the gathered elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device));
    /// let v: Vec<i32> = a.to_raw();
    /// println!("{v:?}");
    /// // [0, 1, 2, 3, 4, 5]
    /// # assert_eq!(v, vec![0, 1, 2, 3, 4, 5]);
    /// ```
    ///
    /// # Panics
    ///
    /// - Panics if the tensor is not one-dimensional.
    ///
    /// For a fallible version, use [`TensorAny::to_raw_f`].
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`Tensor::into_raw`]: consuming form returning the raw buffer.
    /// - [`TensorAny::to_vec`]: copy to a host `Vec<T>`.
    /// - [`asarray`](crate::tensor::asarray::asarray()): the inverse direction (buffer to tensor).
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorAny::to_raw_f`]: fallible version.
    pub fn to_raw(&self) -> <B as DeviceRawAPI<T>>::Raw {
        self.to_raw_f().rstsr_unwrap()
    }
}

impl<T, B, D> Tensor<T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    /// Convert a one-dimensional owned tensor into its raw buffer (fallible).
    ///
    /// See also [`Tensor::into_raw`].
    pub fn into_raw_f(self) -> Result<<B as DeviceRawAPI<T>>::Raw> {
        rstsr_assert_eq!(self.ndim(), 1, InvalidLayout, "into_raw currently only support 1-D tensor")?;
        let layout = self.layout();
        let (idx_min, idx_max) = layout.bounds_index()?;
        if idx_min == 0 && idx_max == self.storage().len() && idx_max == layout.size() && layout.stride()[0] > 0 {
            let (storage, _) = self.into_raw_parts();
            let (data, _) = storage.into_raw_parts();
            return Ok(data.into_raw());
        } else {
            return self.to_raw_f();
        }
    }

    /// Convert a one-dimensional owned tensor into its raw buffer, moving the
    /// buffer when possible.
    ///
    /// The buffer is moved only when the layout spans the whole storage (offset
    /// 0, positive unit stride, and the layout size equal to the storage
    /// length); otherwise the visible elements are gathered into a fresh
    /// buffer. The move is decided by length coverage, not by spare capacity,
    /// so a moved `Vec` keeps its original capacity.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// See also [`Tensor::into_vec`], [`TensorAny::to_raw`].
    pub fn into_raw(self) -> <B as DeviceRawAPI<T>>::Raw {
        self.into_raw_f().rstsr_unwrap()
    }
}

/* #endregion */

/* #region to_vec */

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    /// Copy the elements of a one-dimensional tensor into a host `Vec<T>`.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - `Vec<T>`: the gathered elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device));
    /// let v: Vec<i32> = a.to_vec();
    /// println!("{v:?}");
    /// // [0, 1, 2, 3, 4, 5]
    /// # assert_eq!(v, vec![0, 1, 2, 3, 4, 5]);
    /// ```
    ///
    /// # Notes of API accordance
    ///
    /// - NumPy: `a.tolist()` for a 1-D array ([`numpy.ndarray.tolist`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html))
    /// - RSTSR: `tensor.to_vec()`
    ///
    /// # Panics
    ///
    /// - Panics if the tensor is not one-dimensional.
    ///
    /// For a fallible version, use [`TensorAny::to_vec_f`].
    ///
    /// # See also
    ///
    /// ## Similar function from other crates/libraries
    ///
    /// - NumPy: `a.tolist()` ([`numpy.ndarray.tolist`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html))
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`Tensor::into_vec`]: consuming form returning `Vec<T>`.
    /// - [`TensorAny::to_raw`]: copy to a backend raw buffer.
    /// - [`asarray`](crate::tensor::asarray::asarray()): the inverse direction (buffer to tensor).
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorAny::to_vec_f`]: fallible version.
    pub fn to_vec(&self) -> Vec<T> {
        self.to_vec_f().rstsr_unwrap()
    }

    /// Copy the elements of a one-dimensional tensor into a host `Vec<T>` (fallible).
    ///
    /// See also [`TensorAny::to_vec`].
    pub fn to_vec_f(&self) -> Result<Vec<T>> {
        rstsr_assert_eq!(self.ndim(), 1, InvalidLayout, "to_vec currently only support 1-D tensor")?;
        self.view().into_vec_f()
    }
}

impl<T, B, D> Tensor<T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    /// Convert a one-dimensional owned tensor into a host `Vec<T>` (fallible).
    ///
    /// See also [`Tensor::into_vec`].
    pub fn into_vec_f(self) -> Result<Vec<T>> {
        rstsr_assert_eq!(self.ndim(), 1, InvalidLayout, "into_vec currently only support 1-D tensor")?;
        let layout = self.layout();
        let (idx_min, idx_max) = layout.bounds_index()?;
        if idx_min == 0 && idx_max == self.storage().len() && idx_max == layout.size() && layout.stride()[0] > 0 {
            let (storage, _) = self.into_raw_parts();
            storage.into_cpu_vec()
        } else {
            let data = self.to_raw_f()?;
            let storage = Storage::new(DataOwned::from(data), self.device().clone());
            storage.into_cpu_vec()
        }
    }

    /// Convert a one-dimensional owned tensor into a host `Vec<T>`, moving the
    /// buffer when possible.
    ///
    /// The buffer is moved only when the layout spans the whole storage (offset
    /// 0, positive unit stride, and the layout size equal to the storage
    /// length); otherwise the visible elements are gathered into a fresh
    /// buffer. The move is decided by length coverage, not by spare capacity,
    /// so a moved `Vec` keeps its original capacity. Whether the move happens
    /// at all depends on the device: a host device moves the buffer, while a
    /// device-memory backend copies it to the host.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - `Vec<T>`: the elements, moved or gathered.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device));
    /// let v: Vec<i32> = a.into_vec();
    /// println!("{v:?}");
    /// // [0, 1, 2, 3, 4, 5]
    /// # assert_eq!(v, vec![0, 1, 2, 3, 4, 5]);
    /// ```
    ///
    /// # Notes of API accordance
    ///
    /// - NumPy: `a.tolist()` for a 1-D array ([`numpy.ndarray.tolist`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html))
    /// - RSTSR: `tensor.into_vec()`
    ///
    /// # Panics
    ///
    /// - Panics if the tensor is not one-dimensional.
    ///
    /// For a fallible version, use [`Tensor::into_vec_f`].
    ///
    /// # See also
    ///
    /// ## Similar function from other crates/libraries
    ///
    /// - NumPy: `a.tolist()` ([`numpy.ndarray.tolist`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html))
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::to_vec`]: borrowing form.
    /// - [`TensorAny::to_raw`]: copy to a backend raw buffer.
    /// - [`Tensor::into_raw`]: keep the device-specific raw buffer type.
    ///
    /// ## Variants of this function
    ///
    /// - [`Tensor::into_vec_f`]: fallible version.
    pub fn into_vec(self) -> Vec<T> {
        self.into_vec_f().rstsr_unwrap()
    }
}

impl<'a, T, B, D> TensorView<'a, T, B, D>
where
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    /// Convert a one-dimensional tensor view into a host `Vec<T>` (fallible).
    ///
    /// See also [`TensorAny::to_vec`].
    pub fn into_vec_f(self) -> Result<Vec<T>> {
        rstsr_assert_eq!(self.ndim(), 1, InvalidLayout, "into_vec currently only support 1-D tensor")?;
        let data = self.to_raw_f()?;
        let storage = Storage::new(DataOwned::from(data), self.device().clone());
        storage.into_cpu_vec()
    }

    /// Convert a one-dimensional tensor view into a host `Vec<T>`.
    ///
    /// See also [`TensorAny::to_vec`].
    pub fn into_vec(self) -> Vec<T> {
        self.into_vec_f().rstsr_unwrap()
    }
}

/* #endregion */

/* #region to_scalar */

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T>,
{
    /// Extract the single element of a size-one tensor as a scalar (fallible).
    ///
    /// The fallible form only reports a tensor whose size is not one; reading
    /// the element itself goes through the device and may panic on a device
    /// failure.
    ///
    /// See also [`TensorAny::to_scalar`].
    pub fn to_scalar_f(&self) -> Result<T> {
        let layout = self.layout();
        rstsr_assert_eq!(layout.size(), 1, InvalidLayout)?;
        // Read the single element at the layout offset directly via `get_index`,
        // rather than materializing the whole buffer with `to_vec`. This avoids
        // a full storage clone for a one-element read and works for non-CPU devices
        // (which may not expose a cheap CPU `Vec`). Index 0 was previously read,
        // ignoring slicing/indexing offsets, so e.g. `arange(10).i(9)` (a 0-d view
        // at offset 9) wrongly returned 0 instead of 9.
        Ok(self.storage().get_index(layout.offset()))
    }

    /// Extract the single element of a size-one tensor as a scalar.
    ///
    /// The element is read at the layout offset, so a sliced 0-D view returns
    /// the value it points to, not the first buffer element.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - `T`: the scalar value.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((10, &device));
    /// println!("{}", a.i(9).to_scalar());
    /// // 9
    /// # assert_eq!(a.i(9).to_scalar(), 9);
    /// ```
    ///
    /// # Panics
    ///
    /// - Panics if the tensor does not have exactly one element (including the empty case).
    ///
    /// For a fallible version, use [`TensorAny::to_scalar_f`].
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`Index`] operator `[]`: scalar access by index (boundary-checked).
    /// - [`TensorAny::to_vec`]: extract all elements of a 1-D tensor.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorAny::to_scalar_f`]: fallible version.
    pub fn to_scalar(&self) -> T {
        self.to_scalar_f().rstsr_unwrap()
    }
}

/* #endregion */

/* #region as_ptr */

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>,
{
    /// Address of the tensor's first element in the backend address space.
    ///
    /// For host devices this is a host pointer. For device-memory backends
    /// (e.g. CUDA) this is a device address: it can be compared with other
    /// pointers from the same storage, but it must not be dereferenced on the
    /// host. The pointer is the storage base address advanced by the layout
    /// offset. When the storage itself is empty there is no first element, and
    /// the returned pointer is dangling and aligned, as with [`Vec::as_ptr`];
    /// an empty layout over a non-empty storage still returns the address at
    /// its offset.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Returns
    ///
    /// - `*const T`: the backend address of the element at the layout offset.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device));
    /// let v = a.i(2..);
    /// assert_eq!(a.as_ptr(), a.view().as_ptr());
    /// assert_ne!(a.as_ptr(), v.as_ptr());
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::as_mut_ptr`]: mutable form.
    /// - [`Storage::as_ptr`](crate::storage::device::Storage::as_ptr): storage base address.
    pub fn as_ptr(&self) -> *const T {
        // the layout offset is within the storage by construction; `wrapping_add`
        // keeps an empty storage's dangling base well-defined
        self.storage().as_ptr().wrapping_add(self.layout().offset())
    }

    /// Address of the tensor's first element for writes, in the backend address space.
    ///
    /// For a shared [`TensorArc`] the buffer is detached (copied) before the
    /// address is taken.
    ///
    /// See also [`TensorAny::as_ptr`].
    pub fn as_mut_ptr(&mut self) -> *mut T
    where
        R: DataMutAPI,
    {
        // exclusive borrow provides write provenance; `wrapping_add` keeps an
        // empty storage's dangling base well-defined
        let offset = self.layout().offset();
        self.storage_mut().as_mut_ptr().wrapping_add(offset)
    }
}

/* #endregion */

/* #region view API */

/// API trait for reading a tensor as a view.
///
/// Implemented by every tensor kind; see [`TensorAny::view`] for the contract.
pub trait TensorViewAPI
where
    Self::Dim: DimAPI,
    Self::Backend: DeviceAPI<Self::Type>,
{
    type Type;
    type Backend;
    type Dim;
    /// Get a view of tensor.
    fn view(&self) -> TensorView<'_, Self::Type, Self::Backend, Self::Dim>;
}

impl<R, T, B, D> TensorViewAPI for TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view(&self) -> TensorView<'_, T, B, D> {
        let data = self.data().as_ref();
        let storage = Storage::new(data, self.device().clone());
        let layout = self.layout().clone();
        // SAFETY: view API form — storage and layout carried over unchanged from the
        // validated tensor.
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }
}

impl<R, T, B, D> TensorViewAPI for &TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view(&self) -> TensorView<'_, T, B, D> {
        TensorAny::view(*self)
    }
}

impl<R, T, B, D> TensorViewAPI for &mut TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view(&self) -> TensorView<'_, T, B, D> {
        TensorAny::view(*self)
    }
}

/// API trait for writing through a tensor as a mutable view.
///
/// Implemented by every mutably borrowed tensor kind; see [`TensorAny::view_mut`] for the
/// contract.
pub trait TensorViewMutAPI
where
    Self::Dim: DimAPI,
    Self::Backend: DeviceAPI<Self::Type>,
{
    type Type;
    type Backend;
    type Dim;

    /// Get a mutable view of tensor.
    fn view_mut(&mut self) -> TensorMut<'_, Self::Type, Self::Backend, Self::Dim>;
}

impl<R, T, B, D> TensorViewMutAPI for TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataMutAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view_mut(&mut self) -> TensorMut<'_, T, B, D> {
        let device = self.device().clone();
        let layout = self.layout().clone();
        let data = self.data_mut().as_mut();
        let storage = Storage::new(data, device);
        // SAFETY: view_mut API form — storage and layout carried over unchanged from
        // the validated tensor; exclusive borrow.
        unsafe { TensorBase::new_unchecked(storage, layout) }
    }
}

impl<R, T, B, D> TensorViewMutAPI for &mut TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataMutAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Type = T;
    type Backend = B;
    type Dim = D;

    fn view_mut(&mut self) -> TensorMut<'_, T, B, D> {
        (*self).view_mut()
    }
}

/// API trait for converting a tensor into an owned tensor.
///
/// Implemented by every tensor kind; see [`TensorAny::into_owned`] for the contract.
pub trait TensorIntoOwnedAPI<T, B, D>
where
    D: DimAPI,
    B: DeviceAPI<T>,
{
    /// Convert the tensor into an owned tensor.
    ///
    /// See also [`TensorAny::into_owned`].
    fn into_owned(self) -> Tensor<T, B, D>;
}

impl<R, T, B, D> TensorIntoOwnedAPI<T, B, D> for TensorAny<R, T, B, D>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    R::Data: Clone,
    T: Clone,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, D>,
{
    fn into_owned(self) -> Tensor<T, B, D> {
        TensorAny::into_owned(self)
    }
}

/* #endregion */

/* #region tensor prop for computation */

/// Marker trait for tensors borrowed for a lifetime `'l` and read as views.
///
/// Implemented by `&TensorAny` and [`TensorView`].
pub trait TensorRefAPI<'l>: TensorViewAPI {}
impl<'l, R, T, B, D> TensorRefAPI<'l> for &'l TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    Self: TensorViewAPI,
{
}
impl<'l, T, B, D> TensorRefAPI<'l> for TensorView<'l, T, B, D>
where
    D: DimAPI,
    B: DeviceAPI<T>,
    Self: TensorViewAPI,
{
}

/// Marker trait for tensors mutably borrowed for a lifetime `'l` and written through as views.
///
/// Implemented by `&mut TensorAny` and [`TensorMut`].
pub trait TensorRefMutAPI<'l>: TensorViewAPI {}
impl<'l, R, T, B, D> TensorRefMutAPI<'l> for &mut TensorAny<R, T, B, D>
where
    D: DimAPI,
    R: DataMutAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    Self: TensorViewMutAPI,
{
}
impl<'l, T, B, D> TensorRefMutAPI<'l> for TensorMut<'l, T, B, D>
where
    D: DimAPI,
    B: DeviceAPI<T>,
    Self: TensorViewMutAPI,
{
}

/* #endregion */

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_into_cow() {
        let mut a = arange(3);
        let ptr_a = a.raw().as_ptr();

        let a_mut = a.view_mut();
        let a_cow = a_mut.into_cow();
        println!("{a_cow:?}");

        let a_ref = a.view();
        let a_cow = a_ref.into_cow();
        println!("{a_cow:?}");

        let a_cow = a.into_cow();
        println!("{a_cow:?}");
        let ptr_a_cow = a_cow.raw().as_ptr();
        assert_eq!(ptr_a, ptr_a_cow);
    }

    #[test]
    #[ignore]
    fn test_force_mut() {
        let n = 4096;
        let a = linspace((0.0, 1.0, n * n)).into_shape((n, n));
        for _ in 0..10 {
            let time = std::time::Instant::now();
            for i in 0..n {
                let a_view = a.slice(i);
                let mut a_mut = unsafe { a_view.force_mut() };
                a_mut *= i as f64 / 2048.0;
            }
            println!("Elapsed time {:?}", time.elapsed());
        }
        println!("{a:16.10}");
    }

    #[test]
    #[ignore]
    #[cfg(feature = "rayon")]
    fn test_force_mut_par() {
        use rayon::prelude::*;
        let n = 4096;
        let a = linspace((0.0, 1.0, n * n)).into_shape((n, n));
        for _ in 0..10 {
            let time = std::time::Instant::now();
            (0..n).into_par_iter().for_each(|i| {
                let a_view = a.slice(i);
                let mut a_mut = unsafe { a_view.force_mut() };
                a_mut *= i as f64 / 2048.0;
            });
            println!("Elapsed time {:?}", time.elapsed());
        }
        println!("{a:16.10}");
    }
}
