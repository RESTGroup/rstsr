//! Searchsorted tensor API: [`searchsorted`] with [`SearchSortedArgs`].

use crate::prelude_dev::*;

/* #region searchsorted */

/// Find the positions where values of `x2` would insert into sorted `x1`.
///
/// See also [`searchsorted`].
pub fn searchsorted_f<T, B, D1, D2, AArg>(
    x1: impl TensorViewAPI<Type = T, Backend = B, Dim = D1>,
    x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
    args: AArg,
) -> Result<Tensor<usize, B, IxD>>
where
    D1: DimAPI,
    D2: DimAPI,
    AArg: TryInto<SearchSortedArgs, Error: Into<Error>>,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpSearchSortedAPI<T, T, D2>,
{
    let (x1, x2) = (x1.view(), x2.view());
    let args = args.try_into().map_err(Into::into)?;
    let device = x1.device().clone();
    rstsr_assert!(
        device.same_device(x2.device()),
        DeviceMismatch,
        "searchsorted requires x1 and x2 on the same device."
    )?;
    if let Some(sorter) = &args.sorter {
        rstsr_assert_eq!(
            sorter.len(),
            x1.size(),
            InvalidValue,
            "searchsorted sorter must have the same length as x1."
        )?;
        for &idx in sorter.iter() {
            rstsr_pattern!(idx, 0..x1.size(), InvalidValue, "searchsorted sorter entries must be within x1 bounds.")?;
        }
    }
    let l1: Layout<IxD> = x1.layout().to_dim()?;
    rstsr_assert_eq!(l1.ndim(), 1, InvalidLayout, "searchsorted requires a one-dimensional x1.")?;
    let (storage, layout) =
        device.searchsorted(x1.raw(), &l1, x2.raw(), x2.layout(), args.side.into(), args.sorter.as_deref())?;
    Tensor::new_f(storage, layout)
}

/// Finds the indices into a sorted one-dimensional array `x1` such that, if
/// the corresponding elements in `x2` were inserted before the indices, the
/// order of `x1` would be preserved.
///
/// Output dtype is [`usize`] and the output shape equals `x2`'s shape. The
/// result is freshly allocated with offset 0 and a contiguous layout in the
/// device default order (`shape.new_contig(None, device.default_order())`); it
/// never aliases or inherits the strides/offset of `x2`. `x2` may have any
/// shape and any valid layout, and its elements are searched as-is (they need
/// not be sorted). A 0-D `x2` gives a 0-D output; an empty `x2` gives an empty
/// output with the same shape. Only the memory arrangement of the new tensor
/// follows the default order. This function behaves identically under
/// [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Ordering and sortedness
///
/// Comparisons use the total order of [`ExtSortCmp`]. For real integers,
/// bools and floats this is the natural order with all NaN values equal and
/// after every non-NaN value (including infinities); `-0.0` and `0.0` compare
/// equal and subnormals are ordinary values. For complex values, every finite
/// value is before every NaN-bearing value, and NaN-bearing values compare
/// part-wise lexicographically with a NaN component after a finite component
/// (NumPy-compatible, the same [`ExtSortCmp`] order). No raw input bits are copied or
/// canonicalized: the output is a position tensor.
///
/// `x1` must already be sorted ascending under this order. `searchsorted`
/// does **not** validate sortedness; unsorted `x1` yields unspecified
/// positions. Sort `x1` first with [`sort`], or pass the permutation from
/// [`argsort`] as `sorter` to search an unsorted `x1`. The public [`sort`] and
/// [`argsort`] wrappers decline complex dtypes, so a complex `x1` must be
/// sorted through the direct [`OpSortAPI`] trait (or by the caller) and a
/// complex `sorter` built as a host permutation; `searchsorted` itself accepts
/// complex. The insertion side is defined by the same order:
///
/// - `'left'` returns the first index `i` with `x1[i] >= v` (`x1[i-1] < v <= x1[i]`);
/// - `'right'` returns the first index `i` with `x1[i] > v` (`x1[i-1] <= v < x1[i]`).
///
/// # Sorter
///
/// With `sorter`, the searched sequence is `x1[sorter[j]]`, and returned
/// positions index that permuted sequence (NumPy-compatible). `sorter` must be
/// a permutation of `0..x1.size()` that sorts `x1` ascending; only its length
/// and entry range are validated (the public wrappers check both, including
/// when `x2` is empty), never uniqueness, permutation or sortedness.
/// In-range duplicate entries are therefore accepted but lie outside the
/// permutation precondition and give unspecified results. On CUDA/HIP the host
/// sorter is copied to a device buffer before the launch (a blocking upload on
/// the execution stream) and released before the call returns; there is no
/// host fallback. The CPU devices read the host slice directly.
///
/// # Validation and device behavior
///
/// The public wrappers validate argument conversion, that `x1` and `x2` share
/// a device, sorter length/range, and that `x1` is one-dimensional
/// (`InvalidLayout`). They do not validate sortedness, `x2`'s layout, or the
/// stricter direct-call layout rules. Valid tensor views always satisfy the
/// direct layout preconditions. Direct [`OpSearchSortedAPI`] calls on CUDA/HIP
/// validate `x1` rank, `x1`/`x2` shape and stride structure, offsets, overlap
/// and checked address bounds on the host before any allocation, upload or
/// launch; the CPU direct trait keeps the shared kernel's lenient
/// direct-call behavior. An empty
/// output still validates structural, offset and sorter inputs but skips
/// overlap and bounds for nonempty inputs. See the CUDA/HIP device
/// documentation for the exact error table and costs.
///
/// The full [`ExtSortCmp`] dtype set is supported: `bool`, signed/unsigned
/// integers through 64 bits, `f32`/`f64`, `f16`/`bf16` (with the core `half`
/// feature, default-enabled) and `Complex<f32>`/`Complex<f64>`. The CPU
/// devices also support `i128`/`u128`; `i128`/`u128` are compile-time absent on
/// CUDA/HIP.
///
/// # Parameters
///
/// - `x1`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The one-dimensional array to search into. Must be sorted ascending; otherwise pass `sorter`
///     (a permutation sorting `x1` ascending).
///   - Complex and other dtypes are admitted; the comparison is the total order of [`ExtSortCmp`].
///
/// - `x2`: [`&TensorAny<R, T, B, D>`](TensorAny): the values to insert (any shape).
///
/// - `args`: TryInto [`SearchSortedArgs`]
///
///   - `()`: defaults (`side = "left"`, no sorter).
///   - `"left"` / `"right"` (or [`SearchSide`]): insertion side — `'left'` gives `x1[i-1] < v <=
///     x1[i]`, `'right'` gives `x1[i-1] <= v < x1[i]`.
///   - A `Vec<usize>`: the `sorter` permutation.
///   - `("left" | SearchSide, Vec<usize>)`: both.
///
/// # Returns
///
/// - [`Tensor<usize, B, IxD>`][`Tensor`]
///
///   - Insertion positions, same shape as `x2`; with `sorter`, positions index the permuted
///     sequence (NumPy-compatible).
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x1 = rt::tensor_from_nested!([11, 12, 14, 15, 16], &device);
/// let x2 = rt::tensor_from_nested!([10, 13, 17], &device);
/// println!("{}", rt::searchsorted(&x1, &x2, None));
/// // [ 0 2 5]
/// # assert_eq!(format!("{}", rt::searchsorted(&x1, &x2, None)), "[ 0 2 5]");
/// ```
///
/// Insertion side (`side = "right"`):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x1 = rt::tensor_from_nested!([10, 20, 30], &device);
/// let v = rt::tensor_from_nested!([20], &device);
/// println!("{}", rt::searchsorted(&x1, &v, "left"));
/// // [ 1]
/// println!("{}", rt::searchsorted(&x1, &v, "right"));
/// // [ 2]
/// # assert_eq!(format!("{}", rt::searchsorted(&x1, &v, "left")), "[ 1]");
/// # assert_eq!(format!("{}", rt::searchsorted(&x1, &v, "right")), "[ 2]");
/// ```
///
/// # Overload List
///
/// `args` accepts any [`SearchSortedArgs`] conversion:
///
/// - `()` / `None`: defaults (`side = "left"`, no sorter).
/// - `"left"` / `"right"` (`&str`, `String`) or [`SearchSide`]: the insertion side.
/// - `Vec<usize>` (or `&Vec<usize>`): the `sorter` permutation of `x1`.
/// - `(side, sorter)`: both, with `side` a [`SearchSide`] or `&str`.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x1 = rt::tensor_from_nested!([10, 20, 30], &device);
/// let v = rt::tensor_from_nested!([20], &device);
/// println!("{}", rt::searchsorted(&x1, &v, None)); // defaults
/// // [ 1]
/// println!("{}", rt::searchsorted(&x1, &v, SearchSide::Right)); // enum side
/// // [ 2]
///
/// // sorter: permutation sorting x1 ascending ([2, 1, 3] -> [1, 2, 3])
/// let u1 = rt::tensor_from_nested!([2, 1, 3], &device);
/// let w = rt::tensor_from_nested!([3], &device);
/// println!("{}", rt::searchsorted(&u1, &w, vec![1usize, 0, 2])); // sorter only
/// // [ 2]
/// println!("{}", rt::searchsorted(&u1, &w, (SearchSide::Left, vec![1usize, 0, 2]))); // side + sorter
/// // [ 2]
/// # assert_eq!(format!("{}", rt::searchsorted(&x1, &v, SearchSide::Right)), "[ 2]");
/// # assert_eq!(format!("{}", rt::searchsorted(&u1, &w, vec![1usize, 0, 2])), "[ 2]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `searchsorted(x1, x2, /, *, side='left', sorter=None)` ([`searchsorted`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.searchsorted.html))
/// - NumPy: `numpy.searchsorted(a, v, side='left', sorter=None)` ([`numpy.searchsorted`](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html))
/// - RSTSR: `rt::searchsorted(x1, x2, args)`
///
/// Deviation from NumPy: scalar `x2` should be wrapped with
/// [`asarray`](asarray()) (rstsr functions take tensors). The returned index
/// dtype is [`usize`].
///
/// # Panics
///
/// - Panics if `args` conversion fails (invalid side), `x1` and `x2` are on different devices, the
///   sorter length/range is invalid, or `x1` is not one-dimensional.
///
/// For a fallible version, use [`searchsorted_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`searchsorted`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.searchsorted.html)
/// - NumPy: [`numpy.searchsorted`](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html)
///
/// ## Related functions in RSTSR
///
/// - [`sort`]: produces the sorted order `searchsorted` assumes.
/// - [`argsort`]: produces a valid `sorter` for unsorted `x1`.
///
/// ## Variants of this function
///
/// - [`searchsorted_f`]: fallible version.
/// - [`TensorAny::searchsorted`]: associated method.
/// - [`TensorAny::searchsorted_f`]: associated fallible method.
pub fn searchsorted<T, B, D1, D2, AArg>(
    x1: impl TensorViewAPI<Type = T, Backend = B, Dim = D1>,
    x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
    args: AArg,
) -> Tensor<usize, B, IxD>
where
    D1: DimAPI,
    D2: DimAPI,
    AArg: TryInto<SearchSortedArgs, Error: Into<Error>>,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpSearchSortedAPI<T, T, D2>,
{
    searchsorted_f(x1, x2, args).rstsr_unwrap()
}

impl<R1, T, B, D1> TensorAny<R1, T, B, D1>
where
    R1: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D1: DimAPI,
    B: DeviceAPI<T> + DeviceAPI<usize> + DeviceRawAPI<MaybeUninit<usize>> + DeviceCreationAnyAPI<usize>,
{
    /// Finds the positions where values of `x2` would insert into sorted `x1`.
    ///
    /// See also [`searchsorted`].
    pub fn searchsorted_f<D2, AArg>(
        &self,
        x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
        args: AArg,
    ) -> Result<Tensor<usize, B, IxD>>
    where
        D2: DimAPI,
        AArg: TryInto<SearchSortedArgs, Error: Into<Error>>,
        B: DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceRawAPI<MaybeUninit<usize>>
            + DeviceCreationAnyAPI<usize>
            + OpSearchSortedAPI<T, T, D2>,
    {
        searchsorted_f(self, x2, args)
    }

    /// Finds the positions where values of `x2` would insert into sorted `x1`.
    ///
    /// See also [`searchsorted`].
    pub fn searchsorted<D2, AArg>(
        &self,
        x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
        args: AArg,
    ) -> Tensor<usize, B, IxD>
    where
        D2: DimAPI,
        AArg: TryInto<SearchSortedArgs, Error: Into<Error>>,
        B: DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceRawAPI<MaybeUninit<usize>>
            + DeviceCreationAnyAPI<usize>
            + OpSearchSortedAPI<T, T, D2>,
    {
        searchsorted_f(self, x2, args).rstsr_unwrap()
    }
}

/* #endregion */
