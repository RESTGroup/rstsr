//! Nonzero tensor API: [`nonzero`] returning one index tensor per dimension.

use crate::prelude_dev::*;

/// Returns the indices of the elements that are non-zero.
///
/// See also [`nonzero`].
pub fn nonzero_f<T, B, D>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>,
) -> Result<Vec<Tensor<usize, B, IxD>>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpNonzeroAPI<T, D>,
{
    let tensor = tensor.view();
    let device = tensor.device().clone();
    let ndim = tensor.ndim();
    rstsr_assert!(ndim > 0, InvalidLayout, "nonzero requires ndim > 0.")?;

    // pass 1: count (the output length is data-dependent)
    let count = device.nonzero_count(tensor.raw(), tensor.layout())?;
    // pass 2: one output buffer per dimension, filled with the coordinates of
    // every nonzero element in the device default order
    let mut storages = (0..ndim).map(|_| device.uninit_impl(count)).collect::<Result<Vec<_>>>()?;
    {
        let mut buffers: Vec<_> = storages.iter_mut().map(|s| s.raw_mut()).collect();
        device.nonzero_fill(&mut buffers, tensor.raw(), tensor.layout())?;
    }
    let layout = vec![count].new_contig(None, device.default_order());
    storages
        .into_iter()
        .map(|storage| {
            // SAFETY: `nonzero_fill` wrote exactly `count` coordinates into
            // every buffer.
            let storage = unsafe { <B as DeviceCreationAnyAPI<usize>>::assume_init_impl(storage)? };
            Tensor::new_f(storage, layout.clone())
        })
        .collect()
}

/// Returns the indices of the elements that are non-zero, one 1-D index
/// tensor per dimension.
///
/// Together the returned tensors locate every element that compares unequal
/// to zero (`!= 0`; booleans: `true`; complex: either component nonzero;
/// NaN is nonzero). The k-th tensor holds the k-th coordinate of each
/// nonzero element, in the device default order visit sequence. All index
/// tensors have dtype [`usize`] and equal (data-dependent) lengths; an
/// all-zero or empty input returns one empty tensor per dimension, and a 0-d
/// input raises (there is no axis to index).
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// The coordinate sequence follows the device default order, the `reshape(-1)`
/// order: row-major under [`RowMajor`], column-major under [`ColMajor`], so the
/// same tensor can give different coordinate sequences under the two orders.
/// The returned index tensors are freshly allocated contiguous 1-D [`usize`]
/// tensors with offset 0, one per dimension. See
/// [`order_semantics`](crate::order_semantics).
///
/// # Parameters
///
/// - `tensor`: any tensor view of the element type `T`, with at least one dimension and any dtype
///   the device supports (see `# Device support`).
///
/// # Returns
///
/// - A [`Vec`] of [`Tensor<usize, B, IxD>`][`Tensor`]: one coordinate tensor per dimension, each
///   1-D with the length of the nonzero count.
///
/// # Device support
///
/// Implemented by `DeviceCpuSerial`, by `DeviceFaer` (which the `DeviceCpu` alias names under the
/// default `faer_as_default` feature), by the CPU BLAS device crates (which share the rayon-backed
/// implementation), and by the CUDA and HIP device crates. The CPU devices
/// accept any element type with `ExtZero` and [`PartialEq`], which includes `bool`, the integers
/// through `i128`/`u128`, the floats, `f16`/`bf16`, and the complex pairs; CUDA and HIP accept
/// their comparable dtype set, which excludes `i128`/`u128`.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([[1, 0, 2], [0, 3, 0]], &device);
/// let coords = rt::nonzero(&a);
/// println!("{}", coords[0]);
/// // [ 0 0 1]
/// println!("{}", coords[1]);
/// // [ 0 2 1]
/// # assert_eq!(coords[0].to_vec(), vec![0, 0, 1]);
/// # assert_eq!(coords[1].to_vec(), vec![0, 2, 1]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// The same tensor under the other device default order visits its elements in
/// the column-major sequence:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let a = rt::tensor_from_nested!([[1, 0, 2], [0, 3, 0]], &device);
/// let coords = rt::nonzero(&a);
/// println!("{}", coords[0]);
/// // [ 0 1 0]
/// println!("{}", coords[1]);
/// // [ 0 1 2]
/// # assert_eq!(coords[0].to_vec(), vec![0, 1, 0]);
/// # assert_eq!(coords[1].to_vec(), vec![0, 1, 2]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `nonzero(x, /)` returning a tuple of rank(`x`) index arrays ([`nonzero`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.nonzero.html))
/// - NumPy: `numpy.nonzero(x)` ([`numpy.nonzero`](https://numpy.org/doc/stable/reference/generated/numpy.nonzero.html))
/// - RSTSR: `rt::nonzero(tensor)` (a `Vec` of tensors; the python wrapper builds the tuple)
///
/// Deviation from NumPy: the coordinate sequence follows the device default order, so it matches
/// NumPy's row-major sequence under [`RowMajor`] and is the column-major visit order under
/// [`ColMajor`]. The return container is a [`Vec`] and the index dtype is [`usize`], while NumPy
/// returns a tuple of `intp` arrays. A 0-d input raises in both.
///
/// # Panics
///
/// - Panics if the input is 0-dimensional or if the device returns an error.
///
/// For a fallible version, use [`nonzero_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`nonzero`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.nonzero.html)
/// - NumPy: [`numpy.nonzero`](https://numpy.org/doc/stable/reference/generated/numpy.nonzero.html)
///
/// ## Related functions in RSTSR
///
/// - [`count_nonzero`]: the number of nonzero elements.
///
/// ## Variants of this function
///
/// - [`nonzero_f`]: fallible version.
/// - [`TensorAny::nonzero`]: associated method.
/// - [`TensorAny::nonzero_f`]: associated fallible method.
pub fn nonzero<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> Vec<Tensor<usize, B, IxD>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpNonzeroAPI<T, D>,
{
    nonzero_f(tensor).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpNonzeroAPI<T, D>,
{
    /// Returns the indices of the elements that are non-zero.
    ///
    /// See also [`nonzero`].
    pub fn nonzero_f(&self) -> Result<Vec<Tensor<usize, B, IxD>>> {
        nonzero_f(self)
    }

    /// Returns the indices of the elements that are non-zero.
    ///
    /// See also [`nonzero`].
    pub fn nonzero(&self) -> Vec<Tensor<usize, B, IxD>> {
        nonzero_f(self).rstsr_unwrap()
    }
}
