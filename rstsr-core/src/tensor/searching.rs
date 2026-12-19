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
/// `x1` must already be sorted ascending under the total order of
/// [`ExtSortCmp`]; sortedness is not validated, so an unsorted `x1` gives
/// unspecified positions. For real dtypes [`sort`] produces a sorted `x1`, and
/// [`argsort`] produces a valid `sorter` after `.to_vec()`, because the sorter
/// is host data; a complex `x1` cannot use either, since the public wrappers
/// decline complex, so build its permutation with [`argsort_custom`] or by
/// hand. `x2` may have any shape and any valid layout, and its elements need
/// not be sorted. The order is the one defined by [`ExtSortCmp`], the same
/// order [`sort`] uses: for real values NaN orders after every non-NaN value
/// and `-0.0` and `0.0` compare equal, while for complex values every finite
/// value orders before every NaN-bearing value and NaN-bearing values compare
/// part-wise lexicographically with a NaN component after a finite one.
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `x1`: any tensor view of the element type `T`: the one-dimensional array to search into,
///   sorted ascending under [`ExtSortCmp`]. Its rank is checked at run time; complex dtypes are
///   accepted here, unlike in [`sort`].
/// - `x2`: any tensor view of the same element type `T` and device: the values to insert, of any
///   shape.
///
/// - `args`: TryInto [`SearchSortedArgs`].
///
///   - Overloads:
///     - `()` or `None`: the defaults (`side = "left"`, no sorter).
///     - `"left"` / `"right"` (`&str`, `String`, `&String`) or [`SearchSide`]: the insertion side.
///     - `Vec<usize>` (or `&Vec<usize>`): the `sorter` permutation of `x1`; any `Vec<T>` with `T:
///       Into<usize>` is accepted. The sorter is host data, not a tensor or a slice.
///     - `(side, sorter)`: both, with `side` a [`SearchSide`] or `&str`.
///     - A [`SearchSortedArgs`] value.
///   - `side` selects the first insertion point (`"left"`: `x1[i-1] < v <= x1[i]`) or the last
///     (`"right"`: `x1[i-1] <= v < x1[i]`).
///   - `sorter` must be a permutation of `0..x1.size()` that sorts `x1` ascending; the returned
///     positions then index the permuted sequence `x1[sorter[j]]`. Only its length and entry range
///     are validated, so an in-range duplicate is accepted but lies outside the precondition.
///   - A bare `bool` is not an accepted `args`; [`SearchSide`] converts from `bool` separately.
///
/// # Returns
///
/// - [`Tensor<usize, B, IxD>`][`Tensor`]: insertion positions with the shape of `x2`, freshly
///   allocated and contiguous in the device default order; it never aliases `x2` or inherits its
///   strides. A 0-D `x2` gives a 0-D result, and an empty `x2` an empty result of the same shape.
///
/// # Device support
///
/// Implemented by `DeviceCpuSerial`, by `DeviceFaer` (which the `DeviceCpu` alias names under the
/// default `faer_as_default` feature), by the CPU BLAS device crates (which share the rayon-backed
/// implementation), and by the CUDA and HIP device crates. Every device supports
/// `bool`, integers through 64 bits, `f32`/`f64`, `f16`/`bf16` (enabled for `rstsr-core` through
/// the `half` feature of `rstsr-dtype-traits`), and `Complex<f32>`/`Complex<f64>`; the CPU devices
/// additionally support `i128`/`u128`, which are compile-time absent on CUDA/HIP. On CUDA/HIP a
/// nonempty `sorter` is uploaded to a device buffer before the launch, while the CPU devices read
/// the host slice directly. [`OpSearchSortedAPI`] owns the direct-call validation order and the
/// stream contract.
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
/// Searching an unsorted `x1` through its `sorter` permutation; the returned
/// position indexes the permuted sequence:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // the permutation [1, 0, 2] sorts [2, 1, 3] ascending into [1, 2, 3]
/// let u1 = rt::tensor_from_nested!([2, 1, 3], &device);
/// let w = rt::tensor_from_nested!([3], &device);
/// println!("{}", rt::searchsorted(&u1, &w, vec![1usize, 0, 2]));
/// // [ 2]
/// # assert_eq!(format!("{}", rt::searchsorted(&u1, &w, vec![1usize, 0, 2])), "[ 2]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `searchsorted(x1, x2, /, *, side='left', sorter=None)` ([`searchsorted`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.searchsorted.html))
/// - NumPy: `numpy.searchsorted(a, v, side='left', sorter=None)` ([`numpy.searchsorted`](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html))
/// - RSTSR: `rt::searchsorted(x1, x2, args)`
///
/// Deviation from NumPy: a scalar `x2` must be wrapped with [`asarray`](asarray()), since rstsr
/// functions take tensors, and a 0-D `x2` returns a 0-D tensor rather than a scalar. Both operands
/// must share one element type, with no promotion, while NumPy promotes them. The `sorter` is a
/// host `Vec<usize>`, not a tensor, and the returned index dtype is [`usize`].
///
/// # Panics
///
/// - Panics if `args` conversion fails (invalid side), `x1` and `x2` are on different devices, the
///   sorter length or entry range is invalid, `x1` is not one-dimensional, or the device returns an
///   error.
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
/// - [`sort`]: produces the sorted order `searchsorted` assumes, for real dtypes.
/// - [`argsort`]: produces a valid `sorter` for unsorted `x1` after `.to_vec()`, for real dtypes.
/// - [`argsort_custom`]: produces a `sorter` for complex `x1`.
/// - [`OpSearchSortedAPI`]: the device trait with the direct-call contract.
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
