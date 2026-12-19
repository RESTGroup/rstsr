//! Element-wise mapping over tensors: [`TensorAny::map`], [`TensorAny::mapv`],
//! [`TensorAny::mapi`], [`TensorAny::mapvi`], and their binary counterparts
//! [`TensorAny::mapb`] / [`TensorAny::mapvb`], plus `*_fnmut` variants for
//! non-`Send` closures.
//!
//! Naming: `mapv` passes elements by value (cloned), `mapi`/`mapvi` modify the
//! tensor in place, and `mapb`/`mapvb` map two tensors (broadcast against each
//! other) into a new one.
//!
//! The anchors are [`TensorAny::map`] (a new tensor), [`TensorAny::mapi`] (in
//! place), and [`TensorAny::mapb`] (two tensors); every other entry point is a
//! variant of one of them.

use crate::prelude_dev::*;
use core::mem::transmute;

/* #region map_fnmut */

// map, mapv, mapi, mapvi

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>,
{
    /// Map a `FnMut` function over every element, producing a new tensor.
    ///
    /// See also [`TensorAny::map_fnmut`].
    pub fn map_fnmut_f<'f, TOut>(&self, mut f: impl FnMut(&T) -> TOut + 'f) -> Result<Tensor<TOut, B, D>>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutA_RefB_API<TOut, T, D, dyn FnMut(&mut MaybeUninit<TOut>, &T) + 'f>,
    {
        let la = self.layout();
        let lc = layout_for_array_copy(la, TensorIterOrder::default())?;
        let device = self.device();
        let mut storage_c = device.uninit_impl(lc.bounds_index()?.1)?;
        let mut f_inner = move |c: &mut MaybeUninit<TOut>, a: &T| {
            c.write(f(a));
        };
        device.op_muta_refb_func(storage_c.raw_mut(), &lc, self.raw(), la, &mut f_inner)?;
        // SAFETY: the op above wrote every element of `lc`, which covers the fresh
        // `storage_c` exactly.
        let storage_c = unsafe { B::assume_init_impl(storage_c) }?;
        return Tensor::new_f(storage_c, lc);
    }

    /// Map a `FnMut` function over every element, producing a new tensor.
    ///
    /// Non-`Send` counterpart of [`TensorAny::map`], for closures that capture non-thread-safe
    /// state; it is compile-time absent on the parallel devices.
    ///
    /// See also [`TensorAny::map`].
    pub fn map_fnmut<'f, TOut>(&self, f: impl FnMut(&T) -> TOut + 'f) -> Tensor<TOut, B, D>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutA_RefB_API<TOut, T, D, dyn FnMut(&mut MaybeUninit<TOut>, &T) + 'f>,
    {
        self.map_fnmut_f(f).rstsr_unwrap()
    }

    /// Map a by-value `FnMut` function over every element.
    ///
    /// See also [`TensorAny::mapv_fnmut`].
    pub fn mapv_fnmut_f<'f, TOut>(&self, mut f: impl FnMut(T) -> TOut + 'f) -> Result<Tensor<TOut, B, D>>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        T: Clone,
        B: Op_MutA_RefB_API<TOut, T, D, dyn FnMut(&mut MaybeUninit<TOut>, &T) + 'f>,
    {
        self.map_fnmut_f(move |x| f(x.clone()))
    }

    /// Map a by-value `FnMut` function over every element.
    ///
    /// Non-`Send` counterpart of [`TensorAny::mapv`], for closures that capture non-thread-safe
    /// state; it is compile-time absent on the parallel devices.
    ///
    /// See also [`TensorAny::mapv`].
    pub fn mapv_fnmut<'f, TOut>(&self, mut f: impl FnMut(T) -> TOut + 'f) -> Tensor<TOut, B, D>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        T: Clone,
        B: Op_MutA_RefB_API<TOut, T, D, dyn FnMut(&mut MaybeUninit<TOut>, &T) + 'f>,
    {
        self.map_fnmut_f(move |x| f(x.clone())).rstsr_unwrap()
    }

    /// Modify the tensor in place with a `FnMut` function.
    ///
    /// See also [`TensorAny::mapi_fnmut`].
    pub fn mapi_fnmut_f<'f>(&mut self, mut f: impl FnMut(&mut T) + 'f) -> Result<()>
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        B: Op_MutA_API<T, D, dyn FnMut(&mut MaybeUninit<T>) + 'f>,
    {
        // writing through a broadcast layout would alias elements
        rstsr_assert!(!self.layout().is_broadcasted(), InvalidLayout, "cannot map in place on broadcasted tensor")?;
        let (la, _) = greedy_layout(self.layout(), false);
        let device = self.device().clone();
        // SAFETY: `Vec<T>` -> `Vec<MaybeUninit<T>>` reinterpretation (identical
        // layout); `self` is an initialized buffer written in place.
        let self_raw_mut = unsafe {
            transmute::<&mut <B as DeviceRawAPI<T>>::Raw, &mut <B as DeviceRawAPI<MaybeUninit<T>>>::Raw>(self.raw_mut())
        };
        let mut f_inner = move |x: &mut MaybeUninit<T>| {
            // SAFETY: in-place map — `x` is an initialized element of the caller's buffer
            // (the tensor being mapped); `assume_init_mut` on initialized memory is valid.
            let x_ref = unsafe { x.assume_init_mut() };
            f(x_ref);
        };
        device.op_muta_func(self_raw_mut, &la, &mut f_inner)
    }

    /// Modify the tensor in place with a `FnMut` function.
    ///
    /// Non-`Send` counterpart of [`TensorAny::mapi`], for closures that capture non-thread-safe
    /// state; it is compile-time absent on the parallel devices.
    ///
    /// See also [`TensorAny::mapi`].
    pub fn mapi_fnmut<'f>(&mut self, f: impl FnMut(&mut T) + 'f)
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        B: Op_MutA_API<T, D, dyn FnMut(&mut MaybeUninit<T>) + 'f>,
    {
        self.mapi_fnmut_f(f).rstsr_unwrap()
    }

    /// Modify the tensor in place with a by-value `FnMut` function.
    ///
    /// See also [`TensorAny::mapvi_fnmut`].
    pub fn mapvi_fnmut_f<'f>(&mut self, mut f: impl FnMut(T) -> T + 'f) -> Result<()>
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        T: Clone,
        B: Op_MutA_API<T, D, dyn FnMut(&mut MaybeUninit<T>) + 'f>,
    {
        self.mapi_fnmut_f(move |x| *x = f(x.clone()))
    }

    /// Modify the tensor in place with a by-value `FnMut` function.
    ///
    /// Non-`Send` counterpart of [`TensorAny::mapvi`], for closures that capture non-thread-safe
    /// state; it is compile-time absent on the parallel devices.
    ///
    /// See also [`TensorAny::mapvi`].
    pub fn mapvi_fnmut<'f>(&mut self, f: impl FnMut(T) -> T + 'f)
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        T: Clone,
        B: Op_MutA_API<T, D, dyn FnMut(&mut MaybeUninit<T>) + 'f>,
    {
        self.mapvi_fnmut_f(f).rstsr_unwrap()
    }
}

// map_binary, mapv_binary

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>,
    T: Clone,
{
    /// Map a two-argument `FnMut` function over two tensors.
    ///
    /// See also [`TensorAny::mapb_fnmut`].
    pub fn mapb_fnmut_f<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        mut f: impl FnMut(&T, &T2) -> TOut + 'f,
    ) -> Result<Tensor<TOut, B, DOut>>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn FnMut(&mut MaybeUninit<TOut>, &T, &T2) + 'f>,
    {
        // get tensor views
        let a = self.view();
        let b = other.view();
        // check device and layout
        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        let la = a.layout();
        let lb = b.layout();
        let default_order = a.device().default_order();
        let (la_b, lb_b) = broadcast_layout(la, lb, default_order)?;
        // generate output layout
        let lc = match TensorIterOrder::default() {
            TensorIterOrder::C => la_b.shape().c(),
            TensorIterOrder::F => la_b.shape().f(),
            _ => get_layout_for_binary_op(&la_b, &lb_b, default_order)?,
        };
        // generate empty c
        let device = self.device();
        let mut storage_c = device.uninit_impl(lc.bounds_index()?.1)?;
        let mut f_inner = move |c: &mut MaybeUninit<TOut>, a: &T, b: &T2| {
            c.write(f(a, b));
        };
        device.op_mutc_refa_refb_func(storage_c.raw_mut(), &lc, self.raw(), &la_b, other.raw(), &lb_b, &mut f_inner)?;
        // SAFETY: the op above wrote every element of `lc`, which covers the fresh
        // `storage_c` exactly.
        let storage_c = unsafe { B::assume_init_impl(storage_c) }?;
        Tensor::new_f(storage_c, lc)
    }

    /// Map a two-argument `FnMut` function over two tensors.
    ///
    /// Non-`Send` counterpart of [`TensorAny::mapb`], for closures that capture non-thread-safe
    /// state; it is compile-time absent on the parallel devices.
    ///
    /// See also [`TensorAny::mapb`].
    pub fn mapb_fnmut<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        f: impl FnMut(&T, &T2) -> TOut + 'f,
    ) -> Tensor<TOut, B, DOut>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn FnMut(&mut MaybeUninit<TOut>, &T, &T2) + 'f>,
    {
        self.mapb_fnmut_f(other, f).rstsr_unwrap()
    }

    /// Map a by-value two-argument `FnMut` function over two tensors.
    ///
    /// See also [`TensorAny::mapvb_fnmut`].
    pub fn mapvb_fnmut_f<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        mut f: impl FnMut(T, T2) -> TOut + 'f,
    ) -> Result<Tensor<TOut, B, DOut>>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        T: Clone,
        T2: Clone,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn FnMut(&mut MaybeUninit<TOut>, &T, &T2) + 'f>,
    {
        self.mapb_fnmut_f(other, move |x, y| f(x.clone(), y.clone()))
    }

    /// Map a by-value two-argument `FnMut` function over two tensors.
    ///
    /// Non-`Send` counterpart of [`TensorAny::mapvb`], for closures that capture non-thread-safe
    /// state; it is compile-time absent on the parallel devices.
    ///
    /// See also [`TensorAny::mapvb`].
    pub fn mapvb_fnmut<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        mut f: impl FnMut(T, T2) -> TOut + 'f,
    ) -> Tensor<TOut, B, DOut>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        T: Clone,
        T2: Clone,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn FnMut(&mut MaybeUninit<TOut>, &T, &T2) + 'f>,
    {
        self.mapb_fnmut_f(other, move |x, y| f(x.clone(), y.clone())).rstsr_unwrap()
    }
}

/* #endregion */

/* #region map sync */

// map, mapv, mapi, mapvi

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>,
{
    /// Map a function over every element, producing a new tensor.
    ///
    /// See also [`TensorAny::map`].
    pub fn map_f<'f, TOut>(&self, f: impl Fn(&T) -> TOut + Send + Sync + 'f) -> Result<Tensor<TOut, B, D>>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutA_RefB_API<TOut, T, D, dyn Fn(&mut MaybeUninit<TOut>, &T) + Send + Sync + 'f>,
    {
        let la = self.layout();
        let lc = layout_for_array_copy(la, TensorIterOrder::default())?;
        let device = self.device();
        let mut storage_c = device.uninit_impl(lc.bounds_index()?.1)?;
        let mut f_inner = move |c: &mut MaybeUninit<TOut>, a: &T| {
            c.write(f(a));
        };
        device.op_muta_refb_func(storage_c.raw_mut(), &lc, self.raw(), la, &mut f_inner)?;
        // SAFETY: the op above wrote every element of `lc`, which covers the fresh
        // `storage_c` exactly.
        let storage_c = unsafe { B::assume_init_impl(storage_c) }?;
        return Tensor::new_f(storage_c, lc);
    }

    /// Map a function over every element, producing a new tensor.
    ///
    /// The closure takes each element by reference and returns the mapped
    /// value; the output dtype follows the closure's return type. The closure
    /// must be `Send + Sync` (for parallel devices); for `FnMut` closures see
    /// [`TensorAny::map_fnmut`].
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Parameters
    ///
    /// - `f`: the element-wise mapping function `Fn(&T) -> TOut + Send + Sync`. The element visit
    ///   order is not part of the contract, so a closure with side effects must not depend on it.
    ///
    /// # Returns
    ///
    /// - [`Tensor<TOut, B, D>`][`Tensor`]: a new owned tensor with the shape of `self`, whose dtype
    ///   is the return type of `f`; it never aliases `self`. Its layout is the copy layout of the
    ///   process-wide [`TensorIterOrder::default`] order (initially `K`, which keeps the axis
    ///   arrangement of `self`) and does not follow the device default order.
    ///
    /// # Device support
    ///
    /// Available on `DeviceCpuSerial`, on `DeviceFaer` (which the `DeviceCpu` alias names under the
    /// default `faer_as_default` feature), and on the CPU BLAS device crates, which share the
    /// rayon-backed implementation of the closure-carrying elementwise operator. The CUDA and HIP
    /// device crates do not implement it, so the call is compile-time absent there.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let b = a.map(|x| x * 2);
    /// println!("{b}");
    /// // [[ 0 2 4]
    /// //  [ 6 8 10]]
    /// # assert_eq!(format!("{b}"), "[[ 0 2 4]\n [ 6 8 10]]");
    /// ```
    ///
    /// The output dtype follows the return type of the closure:
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let c = a.map(|x| *x as f64 / 2.0);
    /// println!("{c}");
    /// // [[ 0 0.5 1]
    /// //  [ 1.5 2 2.5]]
    /// # assert_eq!(format!("{c}"), "[[ 0 0.5 1]\n [ 1.5 2 2.5]]");
    /// ```
    ///
    /// # Panics
    ///
    /// - Panics if the output storage cannot be allocated or written.
    ///
    /// For a fallible version, use [`TensorAny::map_f`].
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::mapv`]: elements passed by value.
    /// - [`TensorAny::mapi`]: in-place modification.
    /// - [`TensorAny::mapb`]: two-tensor mapping.
    /// - [`TensorAny::map_fnmut`]: `FnMut` (non-`Send`) closures.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorAny::map_f`]: fallible version.
    /// - [`TensorAny::mapv`] / [`TensorAny::mapv_f`]: elements passed by value.
    /// - [`TensorAny::map_fnmut`] / [`TensorAny::map_fnmut_f`]: `FnMut` (non-`Send`) closures.
    pub fn map<'f, TOut>(&self, f: impl Fn(&T) -> TOut + Send + Sync + 'f) -> Tensor<TOut, B, D>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutA_RefB_API<TOut, T, D, dyn Fn(&mut MaybeUninit<TOut>, &T) + Send + Sync + 'f>,
    {
        self.map_f(f).rstsr_unwrap()
    }

    /// Map a function over every element by value, producing a new tensor.
    ///
    /// See also [`TensorAny::mapv`].
    pub fn mapv_f<'f, TOut>(&self, f: impl Fn(T) -> TOut + Send + Sync + 'f) -> Result<Tensor<TOut, B, D>>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        T: Clone,
        B: Op_MutA_RefB_API<TOut, T, D, dyn Fn(&mut MaybeUninit<TOut>, &T) + Send + Sync + 'f>,
    {
        self.map_f(move |x| f(x.clone()))
    }

    /// Map a function over every element by value, producing a new tensor.
    ///
    /// The closure receives a clone of each element, so `T` must be [`Clone`]; otherwise this is
    /// [`TensorAny::map`].
    ///
    /// See also [`TensorAny::map`].
    pub fn mapv<'f, TOut>(&self, f: impl Fn(T) -> TOut + Send + Sync + 'f) -> Tensor<TOut, B, D>
    where
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        T: Clone,
        B: Op_MutA_RefB_API<TOut, T, D, dyn Fn(&mut MaybeUninit<TOut>, &T) + Send + Sync + 'f>,
    {
        self.map_f(move |x| f(x.clone())).rstsr_unwrap()
    }

    /// Modify the tensor in place by mapping a function over every element.
    ///
    /// See also [`TensorAny::mapi`].
    pub fn mapi_f<'f>(&mut self, f: impl Fn(&mut T) + Send + Sync + 'f) -> Result<()>
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        B: Op_MutA_API<T, D, dyn Fn(&mut MaybeUninit<T>) + Send + Sync + 'f>,
    {
        // writing through a broadcast layout would alias elements
        rstsr_assert!(!self.layout().is_broadcasted(), InvalidLayout, "cannot map in place on broadcasted tensor")?;
        let (la, _) = greedy_layout(self.layout(), false);
        let device = self.device().clone();
        // SAFETY: `Vec<T>` -> `Vec<MaybeUninit<T>>` reinterpretation (identical
        // layout); `self` is an initialized buffer written in place.
        let self_raw_mut = unsafe {
            transmute::<&mut <B as DeviceRawAPI<T>>::Raw, &mut <B as DeviceRawAPI<MaybeUninit<T>>>::Raw>(self.raw_mut())
        };
        let mut f_inner = move |x: &mut MaybeUninit<T>| {
            // SAFETY: in-place map — `x` is an initialized element of the caller's buffer
            // (the tensor being mapped); `assume_init_mut` on initialized memory is valid.
            let x_ref = unsafe { x.assume_init_mut() };
            f(x_ref);
        };
        device.op_muta_func(self_raw_mut, &la, &mut f_inner)
    }

    /// Modify the tensor in place by mapping a function over every element.
    ///
    /// The closure receives each element by mutable reference; `self` keeps its shape, dtype and
    /// layout, and nothing is allocated.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Parameters
    ///
    /// - `f`: the in-place mapping function `Fn(&mut T) + Send + Sync`. The element visit order is
    ///   not part of the contract.
    ///
    /// # Returns
    ///
    /// - `()`: the tensor is modified in place.
    ///
    /// # Device support
    ///
    /// Available on `DeviceCpuSerial`, on `DeviceFaer` (which the `DeviceCpu` alias names under the
    /// default `faer_as_default` feature), and on the CPU BLAS device crates, which share the
    /// rayon-backed implementation of the closure-carrying elementwise operator. The CUDA and HIP
    /// device crates do not implement it, so the call is compile-time absent there.
    ///
    /// # Panics
    ///
    /// - Panics if `self` has a broadcasted layout, because writing through it would alias
    ///   elements.
    ///
    /// For a fallible version, use [`TensorAny::mapi_f`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let mut d = rt::arange((6, &device)).into_shape([2, 3]);
    /// d.mapi(|x| *x += 1);
    /// println!("{d}");
    /// // [[ 1 2 3]
    /// //  [ 4 5 6]]
    /// # assert_eq!(format!("{d}"), "[[ 1 2 3]\n [ 4 5 6]]");
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::map`]: a new tensor instead of in-place modification.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorAny::mapi_f`]: fallible version.
    /// - [`TensorAny::mapvi`] / [`TensorAny::mapvi_f`]: elements passed by value.
    /// - [`TensorAny::mapi_fnmut`] / [`TensorAny::mapi_fnmut_f`]: `FnMut` (non-`Send`) closures.
    pub fn mapi<'f>(&mut self, f: impl Fn(&mut T) + Send + Sync + 'f)
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        B: Op_MutA_API<T, D, dyn Fn(&mut MaybeUninit<T>) + Send + Sync + 'f>,
    {
        self.mapi_f(f).rstsr_unwrap()
    }

    /// Modify the tensor in place by mapping a by-value function over every element.
    ///
    /// See also [`TensorAny::mapvi`].
    pub fn mapvi_f<'f>(&mut self, f: impl Fn(T) -> T + Send + Sync + 'f) -> Result<()>
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        T: Clone,
        B: Op_MutA_API<T, D, dyn Fn(&mut MaybeUninit<T>) + Send + Sync + 'f>,
    {
        self.mapi_f(move |x| *x = f(x.clone()))
    }

    /// Modify the tensor in place by mapping a by-value function over every element.
    ///
    /// The closure receives a clone of each element and its result replaces the element, so `T`
    /// must be [`Clone`]; otherwise this is [`TensorAny::mapi`].
    ///
    /// See also [`TensorAny::mapi`].
    pub fn mapvi<'f>(&mut self, f: impl Fn(T) -> T + Send + Sync + 'f)
    where
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
        T: Clone,
        B: Op_MutA_API<T, D, dyn Fn(&mut MaybeUninit<T>) + Send + Sync + 'f>,
    {
        self.mapvi_f(f).rstsr_unwrap()
    }
}

// map_binary, mapv_binary

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>,
    T: Clone,
{
    /// Map a two-argument function over the elements of two tensors.
    ///
    /// See also [`TensorAny::mapb`].
    pub fn mapb_f<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        f: impl Fn(&T, &T2) -> TOut + Send + Sync + 'f,
    ) -> Result<Tensor<TOut, B, DOut>>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn Fn(&mut MaybeUninit<TOut>, &T, &T2) + Send + Sync + 'f>,
    {
        // get tensor views
        let a = self.view();
        let b = other.view();
        // check device and layout
        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        let la = a.layout();
        let lb = b.layout();
        let default_order = a.device().default_order();
        let (la_b, lb_b) = broadcast_layout(la, lb, default_order)?;
        // generate output layout
        let lc = match TensorIterOrder::default() {
            TensorIterOrder::C => la_b.shape().c(),
            TensorIterOrder::F => la_b.shape().f(),
            _ => get_layout_for_binary_op(&la_b, &lb_b, default_order)?,
        };
        // generate empty c
        let device = self.device();
        let mut storage_c = device.uninit_impl(lc.bounds_index()?.1)?;
        let mut f_inner = move |c: &mut MaybeUninit<TOut>, a: &T, b: &T2| {
            c.write(f(a, b));
        };
        device.op_mutc_refa_refb_func(storage_c.raw_mut(), &lc, self.raw(), &la_b, other.raw(), &lb_b, &mut f_inner)?;
        // SAFETY: the op above wrote every element of `lc`, which covers the fresh
        // `storage_c` exactly.
        let storage_c = unsafe { B::assume_init_impl(storage_c) }?;
        Tensor::new_f(storage_c, lc)
    }

    /// Map a two-argument function over the elements of two tensors, producing a new tensor.
    ///
    /// The two tensors are broadcast against each other before the closure is applied, and the
    /// closure receives the element of `self` and the element of `other` by reference. The output
    /// dtype follows the return type of the closure.
    ///
    /// <div class="warning">
    ///
    /// **Row/Column Major Notice**
    ///
    /// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of
    /// device.
    ///
    /// </div>
    ///
    /// The broadcast rule follows the device default order: shapes are aligned from the last axis
    /// under [`RowMajor`] and from the first axis under [`ColMajor`], so the same pair of shapes
    /// can map, fail, or give another result shape under the other order. See
    /// [`order_semantics`](crate::order_semantics).
    ///
    /// # Parameters
    ///
    /// - `other`: [`&TensorAny<R2, T2, B, D2>`](TensorAny): the second tensor; it must be on the
    ///   same device as `self`.
    /// - `f`: the element-wise mapping function `Fn(&T, &T2) -> TOut + Send + Sync`. The element
    ///   visit order is not part of the contract.
    ///
    /// # Returns
    ///
    /// - [`Tensor<TOut, B, DOut>`][`Tensor`]: a new owned tensor with the broadcast shape and the
    ///   dtype of the closure's return type. Its layout follows the binary-operation rule: the
    ///   contiguous axes of the operands are kept and the remaining axes take the device default
    ///   order.
    ///
    /// # Device support
    ///
    /// Available on `DeviceCpuSerial`, on `DeviceFaer` (which the `DeviceCpu` alias names under the
    /// default `faer_as_default` feature), and on the CPU BLAS device crates, which share the
    /// rayon-backed implementation of the closure-carrying elementwise operator. The CUDA and HIP
    /// device crates do not implement it, so the call is compile-time absent there.
    ///
    /// # Panics
    ///
    /// - Panics if the two tensors are on different devices or their shapes are not
    ///   broadcast-compatible.
    ///
    /// For a fallible version, use [`TensorAny::mapb_f`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let e = rt::full(([2, 3], 10, &device));
    /// let f = a.mapb(&e, |x, y| x + y);
    /// println!("{f}");
    /// // [[ 10 11 12]
    /// //  [ 13 14 15]]
    /// # assert_eq!(format!("{f}"), "[[ 10 11 12]\n [ 13 14 15]]");
    /// ```
    ///
    /// ## Difference between [`RowMajor`] and [`ColMajor`]
    ///
    /// A one-dimensional operand aligns with the last axis under [`RowMajor`] and with the first
    /// axis under [`ColMajor`], so the same pair of shapes is accepted under one order and refused
    /// under the other:
    ///
    /// ```rust
    /// # use rstsr::prelude::*;
    /// # let mut device = DeviceCpu::default();
    /// # device.set_default_order(RowMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let b = rt::arange((3, &device));
    /// let c = a.mapb(&b, |x, y| x + y);
    /// println!("{c}");
    /// // [[ 0 2 4]
    /// //  [ 3 5 7]]
    /// # assert_eq!(format!("{c}"), "[[ 0 2 4]\n [ 3 5 7]]");
    ///
    /// device.set_default_order(ColMajor);
    /// let a = rt::arange((6, &device)).into_shape([2, 3]);
    /// let b = rt::arange((3, &device));
    /// // the leading axes 2 and 3 disagree, so the fallible form returns an error
    /// assert!(a.mapb_f(&b, |x, y| x + y).is_err());
    /// ```
    ///
    /// # See also
    ///
    /// ## Related functions in RSTSR
    ///
    /// - [`TensorAny::map`]: the single-tensor mapping.
    ///
    /// ## Variants of this function
    ///
    /// - [`TensorAny::mapb_f`]: fallible version.
    /// - [`TensorAny::mapvb`] / [`TensorAny::mapvb_f`]: elements passed by value.
    /// - [`TensorAny::mapb_fnmut`] / [`TensorAny::mapb_fnmut_f`]: `FnMut` (non-`Send`) closures.
    pub fn mapb<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        f: impl Fn(&T, &T2) -> TOut + Send + Sync + 'f,
    ) -> Tensor<TOut, B, DOut>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn Fn(&mut MaybeUninit<TOut>, &T, &T2) + Send + Sync + 'f>,
    {
        self.mapb_f(other, f).rstsr_unwrap()
    }

    /// Map a by-value two-argument function over the elements of two tensors.
    ///
    /// See also [`TensorAny::mapvb`].
    pub fn mapvb_f<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        f: impl Fn(T, T2) -> TOut + Send + Sync + 'f,
    ) -> Result<Tensor<TOut, B, DOut>>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        T: Clone,
        T2: Clone,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn Fn(&mut MaybeUninit<TOut>, &T, &T2) + Send + Sync + 'f>,
    {
        self.mapb_f(other, move |x, y| f(x.clone(), y.clone()))
    }

    /// Map a by-value two-argument function over the elements of two tensors.
    ///
    /// The closure receives clones of both elements, so `T` and `T2` must be [`Clone`]; otherwise
    /// this is [`TensorAny::mapb`].
    ///
    /// See also [`TensorAny::mapb`].
    pub fn mapvb<'f, R2, T2, D2, DOut, TOut>(
        &self,
        other: &TensorAny<R2, T2, B, D2>,
        f: impl Fn(T, T2) -> TOut + Send + Sync + 'f,
    ) -> Tensor<TOut, B, DOut>
    where
        R2: DataAPI<Data = <B as DeviceRawAPI<T2>>::Raw>,
        D2: DimAPI,
        DOut: DimAPI,
        D: DimMaxAPI<D2, Max = DOut>,
        T: Clone,
        T2: Clone,
        B: DeviceAPI<TOut> + DeviceCreationAnyAPI<TOut>,
        B: Op_MutC_RefA_RefB_API<T, T2, TOut, DOut, dyn Fn(&mut MaybeUninit<TOut>, &T, &T2) + Send + Sync + 'f>,
    {
        self.mapb_f(other, move |x, y| f(x.clone(), y.clone())).rstsr_unwrap()
    }
}

/* #endregion */

#[cfg(test)]
mod tests_fnmut {
    use super::*;

    #[test]
    fn test_mapv() {
        let device = DeviceCpuSerial::default();
        let mut i = 0;
        let f = |x| {
            i += 1;
            x * 2.0
        };
        let a = asarray((vec![1., 2., 3., 4.], &device));
        let b = a.mapv_fnmut(f);
        assert!(allclose_f64(&b, &vec![2., 4., 6., 8.].into()));
        assert_eq!(i, 4);
        println!("{b:?}");
    }

    #[test]
    fn test_mapv_binary() {
        let device = DeviceCpuSerial::default();
        let mut i = 0;
        let f = |x, y| {
            i += 1;
            2.0 * x + 3.0 * y
        };
        #[cfg(not(feature = "col_major"))]
        {
            // a = np.arange(1, 7).reshape(2, 3)
            // b = np.arange(1, 4)
            // (2 * a + 3 * b).reshape(-1)
            let a = linspace((1., 6., 6, &device)).into_shape([2, 3]);
            let b = linspace((1., 3., 3, &device));
            let c = a.mapvb_fnmut(&b, f);
            assert_eq!(i, 6);
            println!("{c:?}");
            assert!(allclose_f64(&c.raw().into(), &vec![5., 10., 15., 11., 16., 21.].into()));
        }
        #[cfg(feature = "col_major")]
        {
            // a = reshape(range(1, 6), (3, 2))
            // b = reshape(range(1, 3), 3)
            // 2 * a .+ 3 * b
            let a = linspace((1., 6., 6, &device)).into_shape([3, 2]);
            let b = linspace((1., 3., 3, &device));
            let c = a.mapvb_fnmut(&b, f);
            assert_eq!(i, 6);
            println!("{c:?}");
            assert!(allclose_f64(&c.raw().into(), &vec![5., 10., 15., 11., 16., 21.].into()));
        }
    }
}

#[cfg(test)]
mod tests_sync {
    use super::*;

    #[test]
    fn test_mapv() {
        let f = |x| x * 2.0;
        let a = asarray(vec![1., 2., 3., 4.]);
        let b = a.mapv(f);
        assert!(allclose_f64(&b, &vec![2., 4., 6., 8.].into()));
        println!("{b:?}");
    }

    #[test]
    fn test_mapv_binary() {
        let f = |x, y| 2.0 * x + 3.0 * y;
        #[cfg(not(feature = "col_major"))]
        {
            // a = np.arange(1, 7).reshape(2, 3)
            // b = np.arange(1, 4)
            // (2 * a + 3 * b).reshape(-1)
            let a = linspace((1., 6., 6)).into_shape([2, 3]);
            let b = linspace((1., 3., 3));
            let c = a.mapvb(&b, f);
            assert!(allclose_f64(&c.raw().into(), &vec![5., 10., 15., 11., 16., 21.].into()));
        }
        #[cfg(feature = "col_major")]
        {
            // a = reshape(range(1, 6), (3, 2))
            // b = reshape(range(1, 3), 3)
            // 2 * a .+ 3 * b
            let a = linspace((1., 6., 6)).into_shape([3, 2]);
            let b = linspace((1., 3., 3));
            let c = a.mapvb(&b, f);
            assert!(allclose_f64(&c.raw().into(), &vec![5., 10., 15., 11., 16., 21.].into()));
        }
    }
}

#[cfg(test)]
mod tests_broadcast {
    use super::*;

    #[test]
    fn test_mapi_broadcast_err() {
        // a broadcast (stride-0) layout aliases elements; in-place mapping
        // through it is rejected instead of calling `f` on aliased elements
        let mut device = DeviceCpuSerial::default();
        device.set_default_order(RowMajor);
        let a = arange((3.0, &device));
        let (storage, _) = a.into_raw_parts();
        let mut c = Tensor::new(storage, Layout::new([2, 3], [0, 1], 0).unwrap());
        assert!(c
            .mapi_f(|x| {
                *x += 1.0;
            })
            .is_err());
        assert!(c
            .mapi_fnmut_f(|x| {
                *x += 1.0;
            })
            .is_err());
        let v: Vec<_> = c.view().iter().cloned().collect();
        assert_eq!(v, vec![0., 1., 2., 0., 1., 2.]);
    }
}
