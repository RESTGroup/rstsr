//! Vector dot product along specified axes: [`vecdot`] and its variants.

use crate::prelude_dev::*;
use core::mem::transmute;

/// Fresh result layout for `vecdot` and `ext_vecdot`.
///
/// Keeps the binary-op layout while it is alias-free and the contraction is non-empty; an empty
/// contraction (which still writes one value per output) or a broadcast result would otherwise
/// underallocate and alias, so those fall back to the dense default order.
pub(crate) fn vecdot_result_layout<D>(
    lam_b: &Layout<D>,
    lbm_b: &Layout<D>,
    contracted_empty: bool,
    default_order: FlagOrder,
) -> Result<Layout<D>>
where
    D: DimDevAPI,
{
    let layout = match TensorIterOrder::default() {
        TensorIterOrder::C => return Ok(lam_b.shape().c()),
        TensorIterOrder::F => return Ok(lam_b.shape().f()),
        _ => get_layout_for_binary_op(lam_b, lbm_b, default_order)?,
    };
    if contracted_empty || layout.is_broadcasted() {
        return Ok(match default_order {
            FlagOrder::RowMajor => lam_b.shape().c(),
            FlagOrder::ColMajor => lam_b.shape().f(),
        });
    }
    Ok(layout)
}

/// Vector dot product of two arrays.
///
/// Let $\mathbf{a}$ be a vector in `a` and $\mathbf{b}$ be
/// a corresponding vector in `b`. The dot product is defined as:
///
/// $$\mathbf{a} \cdot \mathbf{b} = \sum_{i=0}^{n-1} \overline{a_i}b_i$$
///
/// where the sum is over the axis or axes specified by `axes_pair` (default:
/// last axis) and where $\overline{a_i}$ denotes the complex conjugate if $a_i$
/// is complex and the identity otherwise.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// When both operands have the same number of free (non-contracted) axes, the result is identical
/// under both orders. When they differ in rank, the free axes are aligned from the last axis
/// under [`RowMajor`] and from the first axis under [`ColMajor`], so which axes broadcast, and
/// whether they broadcast at all, depends on the device default order. See
/// [`order_semantics`](crate::order_semantics) for the general rule.
///
/// </div>
///
/// # Parameters
///
/// - `a`: impl [`TensorViewAPI`]
///
///   - The first input array. Note this array is conjugated if it has a complex data type.
///   - Scalar not allowed.
///
/// - `b`: impl [`TensorViewAPI`]
///
///   - The second input array.
///   - Scalar not allowed.
///
/// - `axes_pair`: `impl TryInto<AxesPairIndex<isize>>`
///
///   - The axis or axes over which to compute the dot product.
///   - Default: `-1` (the last axis of each input array).
///   - If an axis is negative, it is counted from the last axis of the corresponding input array.
///   - Overloads:
///     - integer: contract that axis in both `a` and `b`.
///     - `None` or `()`: same as `-1`.
///     - `(axes_a, axes_b)`: contract `axes_a` of `a` with `axes_b` of `b`, where each side is an
///       integer or a collection of integers.
///     - `axes`: shorthand for `(axes, axes)`, contracting the same axes in both inputs. Use a
///       collection (`[0, 1]`, `vec![0, 1]`, a slice); a 2-tuple is the pair overload above.
///     - A nested list of two axis lists (`[[0, 1], [0, 1]]`) is not accepted; write the pair as
///       `([0, 1], [0, 1])`.
///
/// # Returns
///
/// [`Tensor<TA::Output, B, IxD>`]
///
/// - The result shape is the broadcast of the input shapes with the contracted axis removed.
/// - A new owned tensor is returned; the inputs are not modified.
/// - The element type is the product type of the two inputs: no dtype promotion is applied, so
///   mixed primitive dtypes (such as `i32` and `f64`) do not compile. Use [`ext_vecdot`] for
///   Array-API promotion.
///
/// # Examples
///
/// Basic vector dot product:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([1, 2, 3], &device);
/// let b = rt::tensor_from_nested!([4, 5, 6], &device);
/// let result = rt::vecdot(&a, &b, None);
/// println!("{result}");
/// // 32
/// # assert_eq!(format!("{result}"), "32");
/// ```
///
/// 2-dim dot product with a broadcast vector operand:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([[0., 5., 0.], [0., 0., 10.], [0., 6., 8.]], &device);
/// let b = rt::tensor_from_nested!([0., 0.6, 0.8], &device);
/// let result = rt::vecdot(&a, &b, None);
/// println!("{result}");
/// // [ 3 8 10]
/// # assert_eq!(format!("{result}"), "[ 3 8 10]");
/// ```
///
/// Complex vector dot product (conjugates first argument):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// use num::complex::c64;
/// let a = rt::tensor_from_nested!([c64(1., 0.), c64(2., 2.), c64(3., 0.)], &device);
/// let b = rt::tensor_from_nested!([c64(1., 0.), c64(2., 0.), c64(3., 3.)], &device);
/// let result = rt::vecdot(&a, &b, None);
/// println!("{result}");
/// // 14+5i
/// # assert_eq!(format!("{result}"), "14+5i");
/// ```
///
/// Same axes in both inputs (`[0, 1]` is shorthand for `([0, 1], [0, 1])`):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
/// let b = rt::tensor_from_nested!([[5, 6], [7, 8]], &device);
/// let result = rt::vecdot(&a, &b, [0, 1]);
/// println!("{result}");
/// // 70
/// # assert!(rt::allclose(&result, rt::vecdot(&a, &b, ([0, 1], [0, 1])), None));
/// # assert_eq!(format!("{result}"), "70");
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// When the free axes differ in rank, the result depends on the device default order. The free
/// axes `[3]` of `a` and `[2, 3]` of `b` are aligned from the last axis under [`RowMajor`]:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let b = rt::arange((24, &device)).into_shape([2, 3, 4]);
/// let result = rt::vecdot(&a, &b, (1, 2));
/// println!("{:?}", result.shape());
/// // [2, 3]
/// println!("{result}");
/// // [[ 14 126 366]
/// //  [ 86 390 822]]
/// # assert_eq!(result.shape(), &[2, 3]);
/// # assert_eq!(format!("{result}"), "[[ 14 126 366]\n [ 86 390 822]]");
/// ```
///
/// The same call under [`ColMajor`] aligns the free axes from the first axis, where the shapes
/// are incompatible, so it panics:
///
/// ```rust,should_panic
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let b = rt::arange((24, &device)).into_shape([2, 3, 4]);
/// let result = rt::vecdot(&a, &b, (1, 2));
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `vecdot(x1, x2, /, *, axis=-1)` ([`vecdot`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.vecdot.html))
/// - NumPy: `vecdot(x1, x2, /, out=None, *, casting='same_kind', order='K', dtype=None, subok=True[, signature, axes, axis])` ([`numpy.vecdot`](https://numpy.org/doc/stable/reference/generated/numpy.vecdot.html))
/// - RSTSR: `rt::vecdot(a, b, axes_pair)`
///
/// NumPy always aligns the non-contracted axes from the last axis, which is the [`RowMajor`]
/// behavior; under [`ColMajor`] a rank-differing pair broadcasts differently or fails, as shown
/// above.
///
/// The `axes` spelling also differs: NumPy's gufunc form takes `axes=[1, 2]` as one list per
/// operand, while a bare collection here is the same-axes shorthand and the per-operand form is
/// the pair `(axes_a, axes_b)`. A nested list of two axis lists (`[[0, 1], [0, 1]]`) does not
/// compile; write `([0, 1], [0, 1])`.
///
/// # Panics
///
/// - Panics if the contracted axis dimensions do not match.
/// - Panics if the input tensors cannot be broadcast together in the device default order.
/// - Panics if an axis is out of bounds, if a pair side contains duplicated axes, or if the two
///   sides of a pair have different numbers of axes.
/// - Panics if the two inputs are on different devices.
///
/// For a fallible version, use [`vecdot_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API standard: [`vecdot`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.vecdot.html)
/// - NumPy: [`numpy.vecdot`](https://numpy.org/doc/stable/reference/generated/numpy.vecdot.html)
///
/// ## Related functions in RSTSR
///
/// - [`matmul`] - Matrix-matrix product.
/// - [`rt::tblis::tensordot`](https://docs.rs/rstsr-tblis/latest/rstsr_tblis/tensordot_impl/fn.tensordot.html)
///   - Tensor dot product along specified axes.
/// - [`rt::tblis::einsum`](https://docs.rs/rstsr-tblis/latest/rstsr_tblis/einsum_impl/fn.einsum.html)
///   - Einstein summation for tensors.
///
/// ## Variants of this function
///
/// - [`vecdot`] / [`vecdot_f`]: Returning a new tensor.
/// - [`vecdot_from`] / [`vecdot_from_f`]: Writing result to existing tensor.
/// - [`ext_vecdot`] / [`ext_vecdot_f`]: Array-API dtype promotion.
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::vecdot`] / [`TensorAny::vecdot_f`]
///   - [`TensorAny::vecdot_from`] / [`TensorAny::vecdot_from_f`]
pub fn vecdot<TA, TB, DA, DB, B>(
    a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) -> Tensor<TA::Output, B, IxD>
where
    TA: Mul<TB>,
    DA: DimAPI,
    DB: DimAPI,
    B: DeviceVecdotAPI<TA, TB, TA::Output, DA, DB, IxD>
        + DeviceAPI<TA>
        + DeviceAPI<TB>
        + DeviceAPI<TA::Output>
        + DeviceCreationAnyAPI<TA::Output>,
{
    vecdot_f(a, b, axes_pair).rstsr_unwrap()
}

/// Vector dot product of two arrays.
///
/// The destination must have the expected output shape and initialized, non-broadcasted storage.
/// Every logical output element is overwritten, including when the contraction is empty.
///
/// See also [`vecdot`].
pub fn vecdot_from<TA, TB, TC, DA, DB, DC, B>(
    c: impl TensorViewMutAPI<Type = TC, Backend = B, Dim = DC>,
    a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    B: DeviceVecdotAPI<TA, TB, TC, DA, DB, DC> + DeviceAPI<TA> + DeviceAPI<TB> + DeviceAPI<TC>,
{
    vecdot_from_f(c, a, b, axes_pair).rstsr_unwrap()
}

/// Vector dot product of two arrays.
///
/// See also [`vecdot`].
pub fn vecdot_f<TA, TB, DA, DB, B>(
    a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) -> Result<Tensor<TA::Output, B, IxD>>
where
    TA: Mul<TB>,
    DA: DimAPI,
    DB: DimAPI,
    B: DeviceVecdotAPI<TA, TB, TA::Output, DA, DB, IxD>
        + DeviceAPI<TA>
        + DeviceAPI<TB>
        + DeviceAPI<TA::Output>
        + DeviceCreationAnyAPI<TA::Output>,
{
    let (a, b) = (a.view(), b.view());

    // check devices
    let device = a.device().clone();
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;

    // check axis
    let mut axes_pair = axes_pair.try_into().map_err(Into::into)?;
    if axes_pair == AxesPairIndex::None {
        axes_pair = AxesPairIndex::Val(-1);
    }

    let (axes_a, axes_b) = match axes_pair {
        AxesPairIndex::None => unreachable!("already handled above"),
        AxesPairIndex::Val(axis) => {
            if axis < 0 {
                rstsr_pattern!(
                    axis,
                    -(a.ndim().min(b.ndim()) as isize)..=-1,
                    InvalidValue,
                    "axis should be [-N, -1] where N is min(a.ndim, b.ndim)"
                )?;
                let axis_a = axis + a.ndim() as isize;
                let axis_b = axis + b.ndim() as isize;
                (vec![axis_a], vec![axis_b])
            } else {
                rstsr_pattern!(
                    axis,
                    0..(a.ndim().min(b.ndim()) as isize),
                    InvalidValue,
                    "axis should be [0, N) where N is min(a.ndim, b.ndim)"
                )?;
                (vec![axis], vec![axis])
            }
        },
        AxesPairIndex::Pair(axes_a, axes_b) => {
            let axes_a = normalize_axes_index(axes_a, a.ndim(), false, false)?;
            let axes_b = normalize_axes_index(axes_b, b.ndim(), false, false)?;
            rstsr_assert_eq!(
                axes_a.len(),
                axes_b.len(),
                InvalidValue,
                "axes_a and axes_b should have the same length"
            )?;
            (axes_a, axes_b)
        },
    };

    let (las, lam) = a.layout().dim_split_axes(&axes_a)?;
    let (lbs, lbm) = b.layout().dim_split_axes(&axes_b)?;

    rstsr_assert_eq!(
        las.shape(),
        lbs.shape(),
        InvalidLayout,
        "the dimensions of a and b along the contracted axis should be the same"
    )?;

    let default_order = a.device().default_order();
    let (lam_b, lbm_b) = broadcast_layout(&lam, &lbm, default_order)?;
    // generate output layout
    let layout_c = vecdot_result_layout(&lam_b, &lbm_b, las.size() == 0, default_order)?;
    let mut storage_c = device.uninit_impl(layout_c.bounds_index()?.1)?;
    device.vecdot(storage_c.raw_mut(), &layout_c, a.raw(), a.layout(), b.raw(), b.layout(), &axes_a, &axes_b)?;
    // SAFETY: `device.vecdot` above wrote every element of `layout_c`, covering
    // the fresh storage exactly.
    unsafe { Tensor::new_f(B::assume_init_impl(storage_c)?, layout_c) }
}

/// Vector dot product of two arrays.
///
/// See also [`vecdot`].
pub fn vecdot_from_f<TA, TB, TC, DA, DB, DC, B>(
    mut c: impl TensorViewMutAPI<Type = TC, Backend = B, Dim = DC>,
    a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
) -> Result<()>
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    B: DeviceVecdotAPI<TA, TB, TC, DA, DB, DC> + DeviceAPI<TA> + DeviceAPI<TB> + DeviceAPI<TC>,
{
    let (a, b, mut c) = (a.view(), b.view(), c.view_mut());
    // writing through a broadcast layout would alias elements
    rstsr_assert!(!c.layout().is_broadcasted(), InvalidLayout, "cannot write into broadcasted tensor")?;

    // check devices
    let device = c.device().clone();
    rstsr_assert!(device.same_device(a.device()), DeviceMismatch)?;
    rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;

    // check axis
    let mut axes_pair = axes_pair.try_into().map_err(Into::into)?;
    if axes_pair == AxesPairIndex::None {
        axes_pair = AxesPairIndex::Val(-1);
    }

    let (axes_a, axes_b) = match axes_pair {
        AxesPairIndex::None => unreachable!("already handled above"),
        AxesPairIndex::Val(axis) => {
            if axis < 0 {
                rstsr_pattern!(
                    axis,
                    -(a.ndim().min(b.ndim()) as isize)..=-1,
                    InvalidValue,
                    "axis should be [-N, -1] where N is min(a.ndim, b.ndim)"
                )?;
                let axis_a = axis + a.ndim() as isize;
                let axis_b = axis + b.ndim() as isize;
                (vec![axis_a], vec![axis_b])
            } else {
                rstsr_pattern!(
                    axis,
                    0..(a.ndim().min(b.ndim()) as isize),
                    InvalidValue,
                    "axis should be [0, N) where N is min(a.ndim, b.ndim)"
                )?;
                (vec![axis], vec![axis])
            }
        },
        AxesPairIndex::Pair(axes_a, axes_b) => {
            let axes_a = normalize_axes_index(axes_a, a.ndim(), false, false)?;
            let axes_b = normalize_axes_index(axes_b, b.ndim(), false, false)?;
            rstsr_assert_eq!(
                axes_a.len(),
                axes_b.len(),
                InvalidValue,
                "axes_a and axes_b should have the same length"
            )?;
            (axes_a, axes_b)
        },
    };

    let (las, lam) = a.layout().dim_split_axes(&axes_a)?;
    let (lbs, lbm) = b.layout().dim_split_axes(&axes_b)?;

    rstsr_assert_eq!(
        las.shape(),
        lbs.shape(),
        InvalidLayout,
        "the dimensions of a and b along the contracted axis should be the same"
    )?;

    let shape_c_expect = broadcast_shapes_f(&[lam.shape().to_vec(), lbm.shape().to_vec()], device.default_order())?;
    let shape_c = c.shape();
    rstsr_assert_eq!(shape_c_expect, shape_c.as_ref(), InvalidLayout, "incompatible shapes in vecdot")?;

    let c_layout = c.layout().clone();
    // SAFETY: `Vec<TC>` -> `Vec<MaybeUninit<TC>>` reinterpretation (identical
    // layout); `c` is an initialized, writable output buffer.
    let c_raw_mut = unsafe {
        transmute::<&mut <B as DeviceRawAPI<TC>>::Raw, &mut <B as DeviceRawAPI<MaybeUninit<TC>>>::Raw>(c.raw_mut())
    };
    device.vecdot(c_raw_mut, &c_layout, a.raw(), a.layout(), b.raw(), b.layout(), &axes_a, &axes_b)
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// Vector dot product of two arrays.
    ///
    /// See also [`vecdot`].
    pub fn vecdot<TB, DB, TC>(
        &self,
        b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
        axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    ) -> Tensor<TC, B, IxD>
    where
        T: Mul<TB, Output = TC>,
        DB: DimAPI,
        B: DeviceVecdotAPI<T, TB, TC, D, DB, IxD>
            + DeviceAPI<T>
            + DeviceAPI<TB>
            + DeviceAPI<TC>
            + DeviceCreationAnyAPI<TC>,
    {
        vecdot_f(self.view(), b, axes_pair).rstsr_unwrap()
    }

    /// Vector dot product of two arrays.
    ///
    /// See also [`vecdot`].
    pub fn vecdot_f<TB, DB, TC>(
        &self,
        b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
        axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    ) -> Result<Tensor<TC, B, IxD>>
    where
        T: Mul<TB, Output = TC>,
        DB: DimAPI,
        B: DeviceVecdotAPI<T, TB, TC, D, DB, IxD>
            + DeviceAPI<T>
            + DeviceAPI<TB>
            + DeviceAPI<TC>
            + DeviceCreationAnyAPI<TC>,
    {
        vecdot_f(self.view(), b, axes_pair)
    }

    /// Vector dot product of two arrays.
    ///
    /// See also [`vecdot`].
    pub fn vecdot_from<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
        axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    ) where
        DA: DimAPI,
        DB: DimAPI,
        B: DeviceVecdotAPI<TA, TB, T, DA, DB, D> + DeviceAPI<TA> + DeviceAPI<TB>,
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    {
        vecdot_from_f(self, a, b, axes_pair).rstsr_unwrap()
    }

    /// Vector dot product of two arrays.
    ///
    /// See also [`vecdot`].
    pub fn vecdot_from_f<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
        axes_pair: impl TryInto<AxesPairIndex<isize>, Error: Into<Error>>,
    ) -> Result<()>
    where
        DA: DimAPI,
        DB: DimAPI,
        B: DeviceVecdotAPI<TA, TB, T, DA, DB, D> + DeviceAPI<TA> + DeviceAPI<TB>,
        R: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    {
        vecdot_from_f(self, a, b, axes_pair)
    }
}

#[cfg(test)]
mod test {
    use rstsr::prelude::*;

    #[test]
    fn test_vecdot() {
        let mut device = DeviceCpuSerial::default();
        device.set_default_order(RowMajor);
        let a = rt::arange((6, &device)).into_shape((2, 3));
        let b = rt::arange((6, 12, &device)).into_shape((2, 3));
        let c = rt::vecdot(&a, &b, None);
        println!("Result c: {c}");
        let target = rt::tensor_from_nested!([23, 122], &device);
        assert!(rt::allclose(&c, &target, None));

        let a = rt::tensor_from_nested!([[0., 5., 0.], [0., 0., 10.], [0., 6., 8.]], &device);
        let b = rt::tensor_from_nested!([0., 0.6, 0.8], &device);
        let c = rt::vecdot(&a, &b, None);
        println!("Result c: {c}");
        let target = rt::tensor_from_nested!([3., 8., 10.], &device);
        assert!(rt::allclose(&c, &target, None));
    }
}

#[cfg(test)]
mod test_broadcast_gate {
    use crate::prelude_dev::*;

    #[test]
    fn test_vecdot_from_broadcast_err() {
        // a broadcast (stride-0) layout aliases elements; writing through it is
        // rejected instead of writing one element multiple times
        let device = DeviceCpuSerial::default();
        let a = arange((3, &device));
        let b = arange((6, &device)).into_shape((2, 3));
        let (storage, _) = arange((2, &device)).into_raw_parts();
        let mut c = Tensor::new(storage, Layout::new([2], [0], 0).unwrap());
        assert!(vecdot_from_f(c.view_mut(), a.view(), b.view(), -1).is_err());
    }
}
