//! diff tensor API: n-th order discrete differences along an axis.

use crate::prelude_dev::*;

/// Returns the n-th order discrete differences along the given axis.
///
/// See also [`diff`].
pub fn diff_f<R, T, B, D>(
    x: &TensorAny<R, T, B, D>,
    axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
    n: usize,
    prepend: Option<&TensorAny<R, T, B, D>>,
    append: Option<&TensorAny<R, T, B, D>>,
) -> Result<Tensor<T, B, IxD>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataCloneAPI,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    T: Clone + Default + core::ops::Sub<Output = T>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, D>
        + OpAssignAPI<T, Vec<usize>>
        + OpSubAPI<T, T, T, D>,
{
    let axis: AxisIndex<isize> = axis.try_into().map_err(Into::into)?;
    let device = x.device().clone();
    let _ = &device;
    let axis = axis.into_normalized(x.ndim())?;

    // prepend/append must match x's shape outside the axis (tensor-level
    // validation before any concat)
    let check_side = |side: Option<&TensorAny<R, T, B, D>>, name: &str| -> Result<()> {
        if let Some(side) = side {
            rstsr_assert!(
                device.same_device(side.device()),
                DeviceMismatch,
                "diff requires {name} on the same device."
            )?;
            rstsr_assert_eq!(side.ndim(), x.ndim(), InvalidLayout, "diff requires {name} with the same ndim as x.")?;
            for i in 0..x.ndim() {
                if i != axis {
                    rstsr_assert_eq!(
                        side.shape()[i],
                        x.shape()[i],
                        InvalidLayout,
                        "diff requires {name} to match x's shape outside the axis."
                    )?;
                }
            }
        }
        Ok(())
    };
    check_side(prepend, "prepend")?;
    check_side(append, "append")?;

    // concat prepend + x + append along the axis (omitting None sides)
    let mut parts: Vec<&TensorAny<R, T, B, D>> = Vec::new();
    if let Some(pre) = prepend {
        parts.push(pre);
    }
    parts.push(x);
    if let Some(app) = append {
        parts.push(app);
    }
    let concatenated: Tensor<T, B, IxD> = if parts.len() == 1 {
        // single input: copy to a fresh owned tensor (gathers in K order
        // for non-compact layouts)
        TensorIntoOwnedAPI::into_owned(parts[0].view()).into_dim::<IxD>()
    } else {
        concat_f((parts, axis as isize))?
    };

    // n passes of adjacent-difference slicing along the axis: diff = hi - lo
    // via the generic binary subtraction on sliced views
    let mut current = concatenated;
    for _ in 0..n {
        let size = current.shape()[axis];
        if size == 0 {
            break;
        }
        // hi - lo via the device operator directly (views share the shape;
        // no broadcast needed)
        let lo_view = slice_pair_view(&current, axis, 0, size - 1)?;
        let hi_view = slice_pair_view(&current, axis, 1, size)?;
        let cur_shape: &Vec<usize> = current.shape();
        let mut shape_out: Vec<usize> = cur_shape.clone();
        shape_out[axis] = size - 1;
        let layout_out: Layout<IxD> = shape_out.new_contig(None, device.default_order());
        let (_, idx_max) = layout_out.bounds_index()?;
        let mut storage = device.uninit_impl(idx_max)?;
        let layout_out_d: Layout<D> = layout_out.to_dim()?;
        let hi_layout_d: Layout<D> = hi_view.layout().to_dim()?;
        let lo_layout_d: Layout<D> = lo_view.layout().to_dim()?;
        device.op_mutc_refa_refb(
            storage.raw_mut(),
            &layout_out_d,
            hi_view.raw(),
            &hi_layout_d,
            lo_view.raw(),
            &lo_layout_d,
        )?;
        // SAFETY: `op_mutc_refa_refb` above wrote every element of `layout_out`
        // (a broadcast-free same-shape elementwise op covers it exactly).
        let storage = unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(storage)? };
        current = Tensor::new_f(storage, layout_out)?;
    }
    Ok(current)
}

/// Two slices of `t` along `axis` at `[start, stop)`, all other axes full.
fn slice_pair_view<'a, R, T, B, D>(
    t: &'a TensorAny<R, T, B, D>,
    axis: usize,
    start: usize,
    stop: usize,
) -> Result<TensorView<'a, T, B, IxD>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>,
{
    let ndim = t.ndim();
    let mut indexers: Vec<Indexer> = Vec::with_capacity(ndim);
    for i in 0..ndim {
        if i == axis {
            indexers.push(Indexer::Slice(Slice::new(start as isize, stop as isize, 1_isize)));
        } else {
            indexers.push(Indexer::Slice(Slice::new(None, None, None)));
        }
    }
    slice_f(t, indexers)
}

/// Returns the n-th order discrete differences along the given axis.
///
/// Each pass replaces the axis by the differences of adjacent elements
/// (`hi - lo`), so the axis shrinks by one per pass. `prepend` and `append`
/// are concatenated along `axis` before the first pass.
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `x`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor, owned or borrowed.
/// - `axis`: TryInto [`AxisIndex<isize>`]: the axis to difference along; any [`AxisIndex`]
///   conversion is accepted.
///
///   - Overloads:
///     - An integer (`i32`, `i64`, `isize`, `u32`, `u64`, `usize`): that axis; negative values
///       count from the back.
///     - `None` (or `()`): the default, the last axis. This is not NumPy's flatten mode.
/// - `n`: the number of difference passes. A pass on an already-empty axis stops early, matching
///   NumPy. `n = 0` still validates `axis` and concatenates `prepend`/`append`, then returns a copy
///   of that concatenation, whereas NumPy returns its input unchanged.
/// - `prepend` / `append`: optional [`&TensorAny<R, T, B, D>`](TensorAny) values concatenated along
///   `axis` before differencing. They must share the storage representation, dtype, and device of
///   `x`, have its rank, and match its shape outside `axis`, with any size along it. Scalars,
///   lists, and broadcasting are not accepted.
///
/// # Returns
///
/// - [`Tensor<T, B, IxD>`][`Tensor`]: a new owned tensor whose shape is the shape of `x` after
///   concatenating `prepend`/`append` along `axis` and removing `n` adjacent differences, so the
///   axis length is `max(0, len(x) + len(prepend) + len(append) - n)`; an already-empty axis stays
///   empty. For `n >= 1` or with either side the layout is contiguous in the device default order.
///   For `n = 0` without `prepend`/`append` the result is an owned copy of `x`: it keeps the layout
///   of `x` when that layout covers its storage, and otherwise gathers the visible elements into a
///   compact copy in the iteration order of `x`.
///
/// The element type must implement subtraction (`Sub<Output = T>`), which excludes booleans.
///
/// # Device support
///
/// Composed from [`concat`](concat()), slicing, and the binary subtraction operator, so it is
/// available on every device that implements them; there is no dedicated kernel. The dtype set is
/// therefore the device's subtraction set: the CPU devices are generic over `Sub`, while CUDA and
/// HIP cover their arithmetic dtypes (integers through 64 bits, `f32`/`f64`, and complex).
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([1, 4, 9, 16], &device);
/// println!("{}", rt::diff(&a, -1, 1, None, None));
/// // [ 3 5 7]
/// # assert_eq!(format!("{}", rt::diff(&a, -1, 1, None, None)), "[ 3 5 7]");
/// ```
///
/// A second-order difference with an `append` value, and a `prepend` column on a
/// two-dimensional input:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x = rt::tensor_from_nested!([1, 4, 9, 16], &device);
/// let app = rt::tensor_from_nested!([25], &device);
/// println!("{}", rt::diff(&x, -1, 2, None, Some(&app)));
/// // [ 2 2 2]
///
/// let m = rt::arange((4, &device)).into_shape([2, 2]);
/// let p = rt::full(([2, 1], 0, &device));
/// println!("{}", rt::diff(&m, 1, 1, Some(&p), None));
/// // [[ 0 1]
/// //  [ 2 1]]
/// # assert_eq!(format!("{}", rt::diff(&x, -1, 2, None, Some(&app))), "[ 2 2 2]");
/// # assert_eq!(format!("{}", rt::diff(&m, 1, 1, Some(&p), None)), "[[ 0 1]\n [ 2 1]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `diff(x, /, *, axis=-1, n=1, prepend=None, append=None)` ([`diff`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.diff.html))
/// - NumPy: `numpy.diff(a, n=1, axis=-1, prepend=None, append=None)` ([`numpy.diff`](https://numpy.org/doc/stable/reference/generated/numpy.diff.html))
/// - RSTSR: `rt::diff(x, axis, n, prepend, append)`
///
/// Deviation from NumPy: `prepend` and `append` must be tensors of the same storage
/// representation, dtype, and device as `x`, with no scalar expansion and no broadcasting, whereas
/// NumPy expands scalars. `axis` is required here and `None` selects the last axis, while NumPy
/// rejects `axis=None`. `n` is a `usize`, so a negative order is not representable. Booleans are
/// not supported, because the element type must implement subtraction. With `n = 0` rstsr still
/// validates `axis` and concatenates the sides, while NumPy returns its input unchanged.
///
/// # Panics
///
/// - Panics if `axis` is out of range (including a 0-D input), or if `prepend`/`append` are on
///   another device, have another rank, or mismatch the shape of `x` outside `axis`, or if the
///   device returns an error.
///
/// For a fallible version, use [`diff_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`diff`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.diff.html)
/// - NumPy: [`numpy.diff`](https://numpy.org/doc/stable/reference/generated/numpy.diff.html)
///
/// ## Related functions in RSTSR
///
/// - [`concat`](concat()) and [`slice`](slice()): the operations `diff` is composed from.
///
/// ## Variants of this function
///
/// - [`diff_f`]: fallible version.
/// - [`TensorAny::diff`]: associated method.
/// - [`TensorAny::diff_f`]: associated fallible method.
pub fn diff<R, T, B, D>(
    x: &TensorAny<R, T, B, D>,
    axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
    n: usize,
    prepend: Option<&TensorAny<R, T, B, D>>,
    append: Option<&TensorAny<R, T, B, D>>,
) -> Tensor<T, B, IxD>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataCloneAPI,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    T: Clone + Default + core::ops::Sub<Output = T>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, D>
        + OpAssignAPI<T, Vec<usize>>
        + OpSubAPI<T, T, T, D>,
{
    diff_f(x, axis, n, prepend, append).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    <B as DeviceRawAPI<T>>::Raw: Clone,
    R: DataCloneAPI,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    T: Clone + Default + core::ops::Sub<Output = T>,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, D>
        + OpAssignAPI<T, Vec<usize>>
        + OpSubAPI<T, T, T, D>,
{
    /// Returns the n-th order discrete differences along the given axis.
    ///
    /// See also [`diff`].
    pub fn diff_f<AArg>(
        &self,
        axis: AArg,
        n: usize,
        prepend: Option<&TensorAny<R, T, B, D>>,
        append: Option<&TensorAny<R, T, B, D>>,
    ) -> Result<Tensor<T, B, IxD>>
    where
        AArg: TryInto<AxisIndex<isize>, Error: Into<Error>>,
    {
        diff_f(self, axis, n, prepend, append)
    }

    /// Returns the n-th order discrete differences along the given axis.
    ///
    /// See also [`diff`].
    pub fn diff<AArg>(
        &self,
        axis: AArg,
        n: usize,
        prepend: Option<&TensorAny<R, T, B, D>>,
        append: Option<&TensorAny<R, T, B, D>>,
    ) -> Tensor<T, B, IxD>
    where
        AArg: TryInto<AxisIndex<isize>, Error: Into<Error>>,
    {
        diff_f(self, axis, n, prepend, append).rstsr_unwrap()
    }
}
