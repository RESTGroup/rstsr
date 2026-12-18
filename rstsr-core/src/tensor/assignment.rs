//! Assignment of values into tensors: [`assign`] (tensor to tensor, with
//! broadcasting and dtype casting) and [`fill`] (scalar to tensor).

use crate::prelude_dev::*;

/* #region assign */

/// API trait backing [`assign`].
///
/// Implemented for every mutable tensor with a source on the same backend; the source may be
/// owned or borrowed (see [`assign`] for the full contract).
pub trait TensorAssignAPI<TRB> {
    /// Assign the values of `b` into `a` (fallible).
    ///
    /// See also [`assign_f`](assign_f()).
    fn assign_f(a: &mut Self, b: TRB) -> Result<()>;

    /// Assign the values of `b` into `a`.
    ///
    /// See also [`assign`](assign()).
    fn assign(a: &mut Self, b: TRB) {
        Self::assign_f(a, b).rstsr_unwrap()
    }
}

/// Assign the values of `b` into `a` (fallible).
///
/// See also [`assign`].
pub fn assign_f<TRA, TRB>(a: &mut TRA, b: TRB) -> Result<()>
where
    TRA: TensorAssignAPI<TRB>,
{
    TRA::assign_f(a, b)
}

/// Assign the values of `b` into `a` (`a <- b`), broadcasting `b` to `a`'s
/// shape and casting the dtype as needed.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// Assignment is **destination-bound**: `a` is overwritten in place, and its
/// shape, strides, offset, and storage are never changed. Before broadcasting,
/// rank-adding extent-1 source axes at the alignment frontier are ignored:
/// under [`RowMajor`] the leading unit axes of `b` are stripped while `b` has
/// more axes than `a` (NumPy's legacy leading-unit rule), while under
/// [`ColMajor`] the trailing unit axes are stripped instead, mirroring
/// first-axis alignment. The remaining source is broadcast against `a` and
/// must produce exactly `a`'s shape; extra axes, any enlargement of a
/// destination axis, or a broadcast mismatch are rejected with `InvalidLayout`
/// before anything is written. A stride-0 (broadcasted) view is a valid
/// source, but `a` must not be a broadcasted destination view. See
/// [`order_semantics`](crate::order_semantics) for the two device default
/// orders.
///
/// Empty destinations accept sources whose normalized broadcast result has the
/// empty destination shape. A 0-d destination accepts sources that reduce to
/// 0-d after frontier unit-axis normalization (for example `[1]` and `[1, 1]`),
/// which includes scalar element selections.
///
/// # Parameters
///
/// - `a`: the destination tensor (mutable).
/// - `b`: [`TensorAny<R, T, B, D>`](TensorAny) (owned) or [`&TensorAny<R, T, B, D>`](TensorAny)
///   (borrowed view); the source. It is normalized and broadcast to `a`'s shape, and values are
///   cast to `a`'s dtype on the fly.
///
/// # Returns
///
/// `()`; `a` is overwritten in place.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<f32, _> = rt::zeros(([2, 3], &device));
/// let b = rt::arange((6, &device)).into_shape([2, 3]);
/// a.assign(&b);
/// println!("{a}");
/// // [[ 0 1 2]
/// //  [ 3 4 5]]
/// # assert_eq!(format!("{a}"), "[[ 0 1 2]\n [ 3 4 5]]");
/// ```
///
/// Broadcastable sources are repeated element-wise:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut c: Tensor<f32, _> = rt::zeros(([2, 3], &device));
/// let row = rt::tensor_from_nested!([[1.0, 2.0, 3.0]], &device);
/// c.assign(row.view().into_shape([1, 3]));
/// println!("{c}");
/// // [[ 1 2 3]
/// //  [ 1 2 3]]
/// # assert_eq!(format!("{c}"), "[[ 1 2 3]\n [ 1 2 3]]");
/// ```
///
/// Destination-bound assignment strips rank-adding leading unit axes under
/// [`RowMajor`], so a `[1, 2, 3]` source assigns a `[2, 3]` destination:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// let b = rt::tensor_from_nested!([[[10, 20, 30], [40, 50, 60]]], &device);
/// a.assign(&b);
/// println!("{a}");
/// // [[ 10 20 30]
/// //  [ 40 50 60]]
/// # assert_eq!(format!("{a}"), "[[ 10 20 30]\n [ 40 50 60]]");
/// ```
///
/// A source that would enlarge the destination is rejected without writing:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 1], &device));
/// let b = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
/// assert!(a.assign_f(&b).is_err());
/// assert_eq!(format!("{a}"), "[[ 0]\n [ 0]]");
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// Under [`ColMajor`] the frontier is mirrored: trailing rank-adding unit axes
/// are stripped, and lower-rank sources align from the first axis:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// let b = rt::tensor_from_nested!([[[10], [20], [30]], [[40], [50], [60]]], &device);
/// a.assign(&b);
/// println!("{a}");
/// // [[ 10 20 30]
/// //  [ 40 50 60]]
/// # assert_eq!(format!("{a}"), "[[ 10 20 30]\n [ 40 50 60]]");
///
/// let mut c: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// let col = rt::tensor_from_nested!([10, 20], &device);
/// c.assign(&col);
/// println!("{c}");
/// // [[ 10 10 10]
/// //  [ 20 20 20]]
/// # assert_eq!(format!("{c}"), "[[ 10 10 10]\n [ 20 20 20]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[...] = value` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html))
/// - NumPy: `a[...] = b` ([`numpy.indexing`](https://numpy.org/doc/stable/user/basics.indexing.html))
/// - RSTSR: the free function `assign(&mut a, &b)` of `tensor::assignment` (not re-exported in the
///   prelude) or the method `a.assign(&b)`; the dtype cast is implicit.
///
/// Under [`RowMajor`], whole-tensor assignment follows NumPy's `a[...] = b`
/// acceptance, including NumPy's legacy leading-unit strip for rank-adding
/// source axes. The Array API's in-place rule forbids rank-changing RHS shapes,
/// so RSTSR deliberately relaxes that rule under `RowMajor` to match NumPy (a
/// `[1, 3, 4]` source into a `[3, 4]` selection is accepted). Under
/// [`ColMajor`] the strip is mirrored at the trailing end (an RSTSR extension).
///
/// The following differences from NumPy remain: array-valued indexing
/// assignment ([`array_index_assign`](crate::tensor::array_indexing::array_index_assign())),
/// `index_put`, `mask_assign`, and `put_along_axis` keep a strict
/// post-broadcast equality rule without frontier stripping; RSTSR accepts an
/// all-unit RHS for a scalar element or 0-d selection where NumPy rejects any
/// non-0-d RHS; and under `ColMajor`, lower-rank sources align from the first
/// axis (for example `[2, 1] <- [2]` is accepted where NumPy rejects it).
/// Which rank-adding sources are accepted is order-specific. These are
/// recorded in the
/// [NumPy differences registry](https://github.com/RESTGroup/rstsr/blob/main/rstsr-core/tests/tracking/numpy_differences.md).
///
/// # Panics
///
/// - Panics if `b` cannot be broadcast to `a`'s shape after order-frontier unit-axis normalization
///   (extra axes or destination enlargement are rejected), if the devices differ, or if `a` is a
///   broadcasted (read-only) view.
///
/// For a fallible version, use [`assign_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: [`numpy.indexing`](https://numpy.org/doc/stable/user/basics.indexing.html)
///
/// ## Related functions in RSTSR
///
/// - [`fill`]: set every element to a scalar.
/// - [`array_index_assign`](crate::tensor::array_indexing::array_index_assign()): assignment into
///   indexed elements.
/// - [`add_assign`](crate::tensor::operators::exports::add_assign()): in-place arithmetic
///   assignment.
///
/// ## Variants of this function
///
/// - [`assign_f`]: fallible version.
/// - [`TensorAssignAPI`]: trait backing this function.
/// - Associated methods on [`TensorBase`]: [`TensorBase::assign`] / [`TensorBase::assign_f`].
pub fn assign<TRA, TRB>(a: &mut TRA, b: TRB)
where
    TRA: TensorAssignAPI<TRB>,
{
    TRA::assign(a, b)
}

/// Strip rank-adding unit source axes from the broadcast frontier implied by
/// the device default order.
fn trim_source_rank_adding_units(lb: &Layout<IxD>, dst_ndim: usize, default_order: FlagOrder) -> Layout<IxD> {
    let excess = lb.ndim().saturating_sub(dst_ndim);
    if excess == 0 {
        return lb.clone();
    }
    let shape = lb.shape();
    let stride = lb.stride();
    let (start, end) = match default_order {
        RowMajor => {
            let mut start = 0;
            while start < excess && shape[start] == 1 {
                start += 1;
            }
            (start, shape.len())
        },
        ColMajor => {
            let mut end = shape.len();
            while end > 0 && shape.len() - end < excess && shape[end - 1] == 1 {
                end -= 1;
            }
            (0, end)
        },
    };
    let shape = shape[start..end].to_vec();
    let stride = stride[start..end].to_vec();
    // SAFETY: removed axes all have extent 1, so they contribute zero to every
    // reachable offset and add no bounds; offset and remaining stride entries
    // still describe a subset of the validated source layout.
    unsafe { Layout::new_unchecked(shape, stride, lb.offset()) }
}

impl<RA, DA, RB, DB, TA, TB, B> TensorAssignAPI<TensorAny<RB, TB, B, DB>> for TensorAny<RA, TA, B, DA>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<TA>>::Raw>,
    RB: DataAPI<Data = <B as DeviceRawAPI<TB>>::Raw>,
    DA: DimAPI,
    DB: DimAPI,
    B: DeviceAPI<TA> + DeviceAPI<TB> + OpAssignAPI<TA, DA, TB>,
{
    fn assign_f(a: &mut Self, b: TensorAny<RB, TB, B, DB>) -> Result<()> {
        // get tensor views
        let mut a = a.view_mut();
        let b = b.view();
        // check device
        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        let device = a.device().clone();
        // check layout
        rstsr_assert!(!a.layout().is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
        let la = a.layout().to_dim::<IxD>()?;
        let lb = b.layout().to_dim::<IxD>()?;
        let default_order = device.default_order();
        let lb_eff = trim_source_rank_adding_units(&lb, la.ndim(), default_order);
        let (la_b, lb_b) = broadcast_layout_to_first(&la, &lb_eff, default_order)?;
        rstsr_assert!(
            la_b == la,
            InvalidLayout,
            "cannot assign source shape {:?} to destination shape {:?}: broadcast result shape is {:?}",
            lb.shape(),
            la.shape(),
            la_b.shape()
        )?;
        let la = la.into_dim::<DA>()?;
        let lb_b = lb_b.into_dim::<DA>()?;
        // assign
        device.assign(a.raw_mut(), &la, b.raw(), &lb_b)
    }
}

impl<RA, DA, RB, DB, TA, TB, B> TensorAssignAPI<&TensorAny<RB, TB, B, DB>> for TensorAny<RA, TA, B, DA>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<TA>>::Raw>,
    RB: DataAPI<Data = <B as DeviceRawAPI<TB>>::Raw>,
    DA: DimAPI,
    DB: DimAPI,
    B: DeviceAPI<TA> + DeviceAPI<TB> + OpAssignAPI<TA, DA, TB>,
{
    fn assign_f(a: &mut Self, b: &TensorAny<RB, TB, B, DB>) -> Result<()> {
        TensorAssignAPI::assign_f(a, b.view())
    }
}

impl<S, D> TensorBase<S, D>
where
    D: DimAPI,
{
    /// Assign the values of `b` into `a` (fallible).
    ///
    /// See also [`assign_f`](assign_f()).
    pub fn assign_f<TRB>(&mut self, b: TRB) -> Result<()>
    where
        Self: TensorAssignAPI<TRB>,
    {
        assign_f(self, b)
    }

    /// Assign the values of `b` into `a`.
    ///
    /// See also [`assign`](assign()).
    pub fn assign<TRB>(&mut self, b: TRB)
    where
        Self: TensorAssignAPI<TRB>,
    {
        assign(self, b)
    }
}

/* #endregion */

/* #region fill */

/// API trait backing [`fill`].
///
/// Implemented for every mutable tensor with a scalar source (see [`fill`] for the full
/// contract).
pub trait TensorFillAPI<T> {
    /// Fill the tensor with a scalar value (fallible).
    ///
    /// See also [`fill_f`](fill_f()).
    fn fill_f(a: &mut Self, b: T) -> Result<()>;

    /// Fill the tensor with a scalar value.
    ///
    /// See also [`fill`](fill()).
    fn fill(a: &mut Self, b: T) {
        Self::fill_f(a, b).rstsr_unwrap()
    }
}

/// Fill the tensor with a scalar value (fallible).
///
/// See also [`fill`].
pub fn fill_f<TRA, T>(a: &mut TRA, b: T) -> Result<()>
where
    TRA: TensorFillAPI<T>,
{
    TRA::fill_f(a, b)
}

/// Fill the tensor with a scalar value.
///
/// Every element of `a` is set to `b` (cast from `TB` to `TA` as needed). `a`
/// must not be a broadcasted (read-only) view.
///
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Parameters
///
/// - `a`: the destination tensor (mutable).
/// - `b`: the scalar value to fill with.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut d: Tensor<i32, _> = rt::zeros(([2, 2], &device));
/// d.fill(7);
/// println!("{d}");
/// // [[ 7 7]
/// //  [ 7 7]]
/// # assert_eq!(format!("{d}"), "[[ 7 7]\n [ 7 7]]");
/// ```
///
/// # Notes of API accordance
///
/// - NumPy: `a.fill(value)` ([`ndarray.fill`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html))
/// - RSTSR: the free function `fill(&mut a, v)` of `tensor::assignment` (not re-exported in the
///   prelude) or the method `a.fill(v)`.
///
/// # Panics
///
/// - Panics if `a` is a broadcasted (read-only) view.
///
/// For a fallible version, use [`fill_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: [`ndarray.fill`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html)
///
/// ## Related functions in RSTSR
///
/// - [`assign`]: assign a whole tensor.
/// - [`full`]: create a new tensor filled with a value.
///
/// ## Variants of this function
///
/// - [`fill_f`]: fallible version.
/// - [`TensorFillAPI`]: trait backing this function.
/// - Associated methods on [`TensorBase`]: [`TensorBase::fill`] / [`TensorBase::fill_f`].
pub fn fill<TRA, T>(a: &mut TRA, b: T)
where
    TRA: TensorFillAPI<T>,
{
    TRA::fill(a, b)
}

impl<RA, DA, TA, TB, B> TensorFillAPI<TB> for TensorAny<RA, TA, B, DA>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<TA>>::Raw>,
    DA: DimAPI,
    B: DeviceAPI<TA> + OpAssignAPI<TA, DA, TB>,
{
    fn fill_f(a: &mut Self, b: TB) -> Result<()> {
        // check layout
        rstsr_assert!(!a.layout().is_broadcasted(), InvalidLayout, "cannot fill broadcasted tensor")?;
        let la = a.layout().clone();
        let device = a.device().clone();
        device.fill(a.raw_mut(), &la, b)
    }
}

impl<S, D> TensorBase<S, D>
where
    D: DimAPI,
{
    /// Fill the tensor with a scalar value (fallible).
    ///
    /// See also [`fill_f`](fill_f()).
    pub fn fill_f<T>(&mut self, b: T) -> Result<()>
    where
        Self: TensorFillAPI<T>,
    {
        fill_f(self, b)
    }

    /// Fill the tensor with a scalar value.
    ///
    /// See also [`fill`](fill()).
    pub fn fill<T>(&mut self, b: T)
    where
        Self: TensorFillAPI<T>,
    {
        fill(self, b)
    }
}

/* #endregion */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_assign_with_cast() {
        let mut device = DeviceCpuSerial::default();
        device.set_default_order(RowMajor);
        let mut a: Tensor<f32, _> = zeros(([2, 3], &device));
        let b = arange((6i32, &device)).into_shape((2, 3));
        a.assign(&b);
        assert_eq!(a.raw(), &vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]);

        let c: i32 = 10;
        a.fill(c);
        assert_eq!(a.raw(), &vec![10.0f32; 6]);
    }

    #[test]
    #[cfg(feature = "faer")]
    fn test_assign_with_cast_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let mut a: Tensor<f32, _> = zeros(([2, 3], &device));
        let b = arange((6i32, &device)).into_shape((2, 3));
        a.assign(&b);
        assert_eq!(a.raw(), &vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]);

        let c: i32 = 10;
        a.fill(c);
        assert_eq!(a.raw(), &vec![10.0f32; 6]);
    }

    #[test]
    fn test_assign_fill_broadcast_err() {
        // a broadcast (stride-0) layout aliases elements; writing through it
        // is rejected instead of assigning one element multiple times
        let mut device = DeviceCpuSerial::default();
        device.set_default_order(RowMajor);
        let a = arange((3.0, &device));
        let (storage, _) = a.into_raw_parts();
        let mut c = Tensor::new(storage, Layout::new([2, 3], [0, 1], 0).unwrap());
        let b = arange((6.0, &device)).into_shape([2, 3]);
        assert!(c.assign_f(&b).is_err());
        assert!(c.fill_f(1.0).is_err());
        // reading the broadcast tensor is unaffected
        let v: Vec<_> = c.view().iter().cloned().collect();
        assert_eq!(v, vec![0., 1., 2., 0., 1., 2.]);
    }
}
