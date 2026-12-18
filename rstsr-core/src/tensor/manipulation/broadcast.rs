//! Broadcasting: shape computation ([`broadcast_shapes`]) and broadcast views ([`to_broadcast`],
//! [`broadcast_arrays`]).

use crate::prelude_dev::*;

/* #region broadcast_shapes */

/// Broadcasts shapes against each other and returns the resulting shape.
///
/// This function computes the shape that results from broadcasting the given
/// shapes against one another according to the standard broadcasting rules.
/// It does not require actual tensor data, only the shapes.
///
/// The `order` argument, not the device default order, decides how shapes are aligned:
/// [`RowMajor`] aligns them from the last axis, [`ColMajor`] from the first axis. No device is
/// consulted. See [`order_semantics`](crate::order_semantics) for the two orders.
///
/// # Parameters
///
/// - `shapes`: A slice of shapes, where each shape is [`IxD`] (`Vec<usize>`).
/// - `order`: The memory order ([`RowMajor`] or [`ColMajor`]) that determines how broadcasting
///   rules are applied.
///
/// # Returns
///
/// - `IxD`: The resulting shape after broadcasting all input shapes together.
///   - An empty `shapes` gives an empty shape, and a single shape is returned unchanged.
///
/// # Examples
///
/// Broadcast two shapes in row-major order:
///
/// ```rust
/// # use rstsr::prelude::*;
/// // A      (4d array):  8 x 1 x 6 x 1
/// // B      (3d array):      7 x 1 x 5
/// // ---------------------------------
/// // Result (4d array):  8 x 7 x 6 x 5
/// let shape1 = vec![8, 1, 6, 1];
/// let shape2 = vec![7, 1, 5];
/// let result = rt::broadcast_shapes(&[shape1, shape2], RowMajor);
/// println!("{:?}", result);
/// // [8, 7, 6, 5]
/// # assert_eq!(result, vec![8, 7, 6, 5]);
/// ```
///
/// In col-major order, the broadcasting is applied from the left instead of right:
///
/// ```rust
/// # use rstsr::prelude::*;
/// // A      (4d array):  1 x 6 x 1 x 8
/// // B      (3d array):  5 x 1 x 7
/// // ---------------------------------
/// // Result (4d array):  5 x 6 x 7 x 8
/// let shape1 = vec![1, 6, 1, 8];
/// let shape2 = vec![5, 1, 7];
/// let result = rt::broadcast_shapes(&[shape1, shape2], ColMajor);
/// println!("{:?}", result);
/// // [5, 6, 7, 8]
/// # assert_eq!(result, vec![5, 6, 7, 8]);
/// ```
///
/// Broadcast multiple shapes:
///
/// ```rust
/// # use rstsr::prelude::*;
/// // Three shapes: (1,), (3, 1), (3, 4) -> (3, 4)
/// let shapes = vec![vec![1], vec![3, 1], vec![3, 4]];
/// let result = rt::broadcast_shapes(&shapes, RowMajor);
/// println!("{:?}", result);
/// // [3, 4]
/// # assert_eq!(result, vec![3, 4]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `broadcast_shapes(*shapes)` ([`broadcast_shapes`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.broadcast_shapes.html))
/// - NumPy: `numpy.broadcast_shapes(*shapes)` ([`numpy.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html))
/// - RSTSR: `rt::broadcast_shapes(shapes, order)`
///
/// RSTSR takes the shapes as a slice and requires the `order` argument. NumPy and the Array API
/// align shapes from the last axis, which is RSTSR's [`RowMajor`] behavior; [`ColMajor`] aligns
/// them from the first axis.
///
/// # Panics
///
/// Panics if the shapes cannot be broadcast together in the given order.
///
/// For a fallible version, use [`broadcast_shapes_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API: [`broadcast_shapes`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.broadcast_shapes.html)
/// - NumPy: [`numpy.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html)
///
/// ## Related functions in RSTSR
///
/// - [`broadcast_arrays`]: Broadcasts any number of arrays against each other.
/// - [`broadcast_to`]: Broadcasts an array to a specified shape.
///
/// ## Variants of this function
///
/// - [`broadcast_shapes_f`]: Fallible version, actual implementation.
pub fn broadcast_shapes(shapes: &[IxD], order: FlagOrder) -> IxD {
    broadcast_shapes_f(shapes, order).rstsr_unwrap()
}

/// Broadcasts shapes against each other and returns the resulting shape.
///
/// See also [`broadcast_shapes`].
pub fn broadcast_shapes_f(shapes: &[IxD], order: FlagOrder) -> Result<IxD> {
    // fast return if empty or single shape
    if shapes.is_empty() {
        return Ok(vec![]);
    }
    if shapes.len() == 1 {
        return Ok(shapes[0].clone());
    }

    // iteratively broadcast all shapes
    let mut result = shapes[0].clone();
    for shape in shapes.iter().skip(1) {
        let (new_result, _, _) = broadcast_shape(shape, &result, order)?;
        result = new_result;
    }
    Ok(result)
}

/* #endregion */

/* #region broadcast_arrays */

/// Broadcasts any number of arrays against each other.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Overloads Table
///
/// Reference-input forms output views sharing the inputs' memory,
/// `Vec<TensorView<'a, T, B, IxD>>`:
///
/// - `broadcast_arrays(tensors: Vec<&'a TensorAny<R, T, B, IxD>>) -> Vec<TensorView<'a, T, B,
///   IxD>>`
/// - `broadcast_arrays(tensors: &Vec<&'a TensorAny<R, T, B, IxD>>) -> Vec<TensorView<'a, T, B,
///   IxD>>`
/// - `broadcast_arrays(tensors: [&'a TensorAny<R, T, B, IxD>; N]) -> Vec<TensorView<'a, T, B,
///   IxD>>`
///
/// By-value forms consume the inputs and output `Vec<TensorAny<R, T, B, IxD>>` (owned stride-0
/// tensors when the inputs own their data, aliasing the inputs' own storages):
///
/// - `broadcast_arrays(tensors: Vec<TensorAny<R, T, B, IxD>>) -> Vec<TensorAny<R, T, B, IxD>>`
/// - `broadcast_arrays(tensors: [TensorAny<R, T, B, IxD>; N]) -> Vec<TensorAny<R, T, B, IxD>>`
///
/// All forms only accept dynamic shape tensors ([`IxD`]).
///
/// # Parameters
///
/// - `tensors`: the tensors to be broadcasted.
///   - All must have the same dtype (enforced by the types) and be on the same device (checked
///     against the device of the first tensor).
///   - The default order of that device decides how the shapes are aligned.
///   - A single tensor is returned unchanged, without any broadcasting check.
///
/// # Returns
///
/// - By-value inputs: [`Vec<TensorAny<R, T, B, IxD>>`](TensorAny)
///
///   - A vector of broadcasted tensors. Each tensor has the same shape after broadcasting.
///   - Each output keeps the ownership of its input: an owned input stays owned, and a view input
///     stays a view. No data is copied.
///   - The tensors are typically not contiguous (with zero strides at the broadcasted axes).
///     Writing values to broadcasted tensors is dangerous, but RSTSR will generally not panic on
///     this behavior. Perform [`to_contig`] afterwards if requires owned contiguous tensors.
/// - Reference inputs: `Vec<TensorView<'a, T, B, IxD>>` - broadcast views (stride-0 axes) over the
///   inputs' memory; no data is copied.
///
/// # Examples
///
/// The following example demonstrates how to use `broadcast_arrays` to broadcast two tensors:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::asarray((vec![1, 2, 3], &device)).into_shape([3]);
/// println!("{a}");
/// // [ 1 2 3]
/// let b = rt::asarray((vec![4, 5], &device)).into_shape([2, 1]);
/// println!("{b}");
/// // [[ 4]
/// //  [ 5]]
///
/// let result = rt::broadcast_arrays(vec![a, b]);
/// println!("broadcasted a:\n{:}", result[0]);
/// // [[ 1 2 3]
/// //  [ 1 2 3]]
/// println!("broadcasted b:\n{:}", result[1]);
/// // [[ 4 4 4]
/// //  [ 5 5 5]]
/// ```
///
/// With reference inputs, the results are views sharing the inputs' memory:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::asarray((vec![1, 2, 3], &device)).into_shape([3]);
/// let b = rt::asarray((vec![4, 5], &device)).into_shape([2, 1]);
/// let result = rt::broadcast_arrays([&a, &b]);
/// println!("broadcasted a:\n{:}", result[0]);
/// // [[ 1 2 3]
/// //  [ 1 2 3]]
/// println!("{:?}", result[0].layout());
/// // 2-Dim (dyn), contiguous: Custom
/// // shape: [2, 3], stride: [0, 1], offset: 0
/// # assert_eq!(result[0].stride(), &[0, 1]);
/// # assert_eq!(result[1].stride(), &[1, 0]);
/// ```
///
/// Please note that the above code only works in [`RowMajor`].
///
/// For [`ColMajor`] order, the broadcasting will fail, because the broadcasting rules are applied
/// differently, shapes are incompatible (for col-major, broadcast comparison starts from left
/// instead of row-major's right):
///
/// ```rust,should_panic
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// device.set_default_order(ColMajor);
/// let a = rt::asarray((vec![1, 2, 3], &device)).into_shape([3]);
/// let b = rt::asarray((vec![4, 5], &device)).into_shape([2, 1]);
/// let result = rt::broadcast_arrays(vec![a, b]);
/// ```
///
/// You need to make the following changes to let [`ColMajor`] case work:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// device.set_default_order(ColMajor);
/// let a = rt::asarray((vec![1, 2, 3], &device)).into_shape([1, 3]);
/// let b = rt::asarray((vec![4, 5], &device)).into_shape([2, 1]);
/// let result = rt::broadcast_arrays_f(vec![a, b]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `broadcast_arrays(*arrays)` ([`broadcast_arrays`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.broadcast_arrays.html))
/// - NumPy: `numpy.broadcast_arrays(*args, subok=False)` ([`numpy.broadcast_arrays`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_arrays.html))
/// - RSTSR: `rt::broadcast_arrays(tensors)`
///
/// # Panics
///
/// Panics if the tensors cannot be broadcast together in the default order of their device, or if
/// a tensor is on a different device than the first one.
///
/// For a fallible version, use [`broadcast_arrays_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API: [`broadcast_arrays`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.broadcast_arrays.html)
/// - NumPy: [`numpy.broadcast_arrays`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_arrays.html)
///
/// ## Related functions in RSTSR
///
/// - [`to_broadcast`]: Broadcasts a single array to a specified shape.
///
/// ## Variants of this function
///
/// - [`broadcast_arrays_f`]: Fallible version, actual implementation.
pub fn broadcast_arrays<Args, Inp>(args: Args) -> Args::Out
where
    Args: BroadcastArraysAPI<Inp>,
{
    Args::broadcast_arrays(args)
}

/// Broadcasts any number of arrays against each other.
///
/// See also [`broadcast_arrays`].
pub fn broadcast_arrays_f<Args, Inp>(args: Args) -> Result<Args::Out>
where
    Args: BroadcastArraysAPI<Inp>,
{
    Args::broadcast_arrays_f(args)
}

/// API trait backing [`broadcast_arrays`].
pub trait BroadcastArraysAPI<Inp> {
    type Out;

    fn broadcast_arrays_f(self) -> Result<Self::Out>;
    fn broadcast_arrays(self) -> Self::Out
    where
        Self: Sized,
    {
        Self::broadcast_arrays_f(self).rstsr_unwrap()
    }
}

impl<R, T, B> BroadcastArraysAPI<()> for Vec<TensorAny<R, T, B, IxD>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Out = Vec<TensorAny<R, T, B, IxD>>;

    fn broadcast_arrays_f(self) -> Result<Self::Out> {
        let tensors = self;
        // fast return if there is only zero/one tensor
        if tensors.len() <= 1 {
            return Ok(tensors);
        }
        let device_b = tensors[0].device().clone();
        let default_order = device_b.default_order();
        let mut shape_b = tensors[0].shape().clone();
        for tensor in tensors.iter().skip(1) {
            rstsr_assert!(device_b.same_device(tensor.device()), DeviceMismatch)?;
            let shape = tensor.shape();
            let (shape, _, _) = broadcast_shape(shape, &shape_b, default_order)?;
            shape_b = shape;
        }
        let mut tensors_new = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let tensor = into_broadcast_f(tensor, shape_b.clone())?;
            tensors_new.push(tensor);
        }
        return Ok(tensors_new);
    }
}

impl<'a, R, T, B> BroadcastArraysAPI<()> for Vec<&'a TensorAny<R, T, B, IxD>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Out = Vec<TensorView<'a, T, B, IxD>>;

    fn broadcast_arrays_f(self) -> Result<Self::Out> {
        // views of the inputs; the core implementation above is layout-only
        // and instantiates with R = DataRef<'a>, so no data is copied
        let views = self
            .into_iter()
            .map(|tensor| {
                let tensor_ref: &'a TensorAny<R, T, B, IxD> = tensor;
                tensor_ref.view().into_dim::<IxD>()
            })
            .collect::<Vec<_>>();
        broadcast_arrays_f(views)
    }
}

// implementation for reference tensors
impl<'a, R, T, B> BroadcastArraysAPI<()> for &Vec<&'a TensorAny<R, T, B, IxD>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Out = Vec<TensorView<'a, T, B, IxD>>;

    fn broadcast_arrays_f(self) -> Result<Self::Out> {
        BroadcastArraysAPI::broadcast_arrays_f(self.to_vec())
    }
}

impl<'a, R, T, B, const N: usize> BroadcastArraysAPI<()> for [&'a TensorAny<R, T, B, IxD>; N]
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Out = Vec<TensorView<'a, T, B, IxD>>;

    fn broadcast_arrays_f(self) -> Result<Self::Out> {
        BroadcastArraysAPI::broadcast_arrays_f(self.to_vec())
    }
}

// implementation for owned tensors consumed by value from an array
impl<R, T, B, const N: usize> BroadcastArraysAPI<()> for [TensorAny<R, T, B, IxD>; N]
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    type Out = Vec<TensorAny<R, T, B, IxD>>;

    fn broadcast_arrays_f(self) -> Result<Self::Out> {
        BroadcastArraysAPI::broadcast_arrays_f(Vec::from(self))
    }
}

/* #endregion */

/* #region broadcast_to */

/// Broadcasts an array to a specified shape.
///
/// See also [`to_broadcast`].
pub fn into_broadcast_f<R, T, B, D, D2>(tensor: TensorAny<R, T, B, D>, shape: D2) -> Result<TensorAny<R, T, B, D2>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI + DimMaxAPI<D2, Max = D2>,
    D2: DimAPI,
{
    let shape1 = tensor.shape();
    let shape2 = &shape;
    let default_order = tensor.device().default_order();
    let (shape, tp1, _) = broadcast_shape(shape1, shape2, default_order)?;
    // For broadcast_to, the result shape must match the target shape exactly
    // This ensures we cannot broadcast from higher dimensions to lower dimensions
    rstsr_assert_eq!(
        shape.as_ref(),
        shape2.as_ref(),
        InvalidLayout,
        "Cannot broadcast to a shape with fewer dimensions or incompatible size."
    )?;
    let (storage, layout) = tensor.into_raw_parts();
    let layout = update_layout_by_shape(&layout, &shape, &tp1, default_order)?;
    // SAFETY: `update_layout_by_shape` only adds/expands axes with stride 0; the
    // reachable element set is unchanged from the validated input layout.
    unsafe { Ok(TensorBase::new_unchecked(storage, layout)) }
}

/// Broadcasts an array to a specified shape.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor to be broadcasted.
///   - Note on variant [`into_broadcast`]: it takes the input tensor by value and keeps its
///     ownership, and will not perform change to underlying data, only layout changes.
///
/// - `shape`: impl [`DimAPI`]
///
///   - The shape of the desired output tensor after broadcasting.
///   - It must be exactly the shape that broadcasting the input produces; a shape of lower rank or
///     with an incompatible size is rejected.
///   - Please note [`IxD`] (`Vec<usize>`) and [`Ix<N>`] (`[usize; N]`) behaves differently here.
///     [`IxD`] will give dynamic shape tensor, while [`Ix<N>`] will give static shape tensor.
///     Unless you are handling static-shape tensors, always use [`IxD`] (`Vec<usize>`) to specify
///     shape.
///
/// # Returns
///
/// - [`TensorView<'_, T, B, D2>`]
///
///   - A readonly view on the original tensor with the given shape. It is typically not contiguous
///     (perform [`to_contig`] afterwards if you require contiguous owned tensors).
///   - Furthermore, more than one element of a broadcasted tensor may refer to a single memory
///     location (zero strides at the broadcasted axes). Writing values to broadcasted tensors is
///     dangerous, but RSTSR will generally not panic on this behavior.
///   - If you want to convert the tensor itself (taking the ownership instead of returning view),
///     use [`into_broadcast`] instead.
///
/// # Examples
///
/// The following example demonstrates how to use `to_broadcast` to broadcast a 1-D tensor
/// (3-element vector) to a 2-D tensor (2x3 matrix) by repeating the original data along a new axis.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // broadcast (3, ) -> (2, 3) in row-major:
/// let a = rt::tensor_from_nested!([1, 2, 3], &device);
/// let result = a.to_broadcast(vec![2, 3]);
/// println!("{result}");
/// // [[ 1 2 3]
/// //  [ 1 2 3]]
/// ```
///
/// Please note the above example is only working in RowMajor order. In ColMajor order, the
/// broadcasting will be done along the other axis:
///
/// ```rust,should_panic
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// device.set_default_order(ColMajor);
/// let a = rt::tensor_from_nested!([1, 2, 3], &device);
/// // in col-major, broadcast (3, ) -> (2, 3) will panic:
/// let result = a.to_broadcast(vec![2, 3]);
/// ```
///
/// The correct shape for col-major is `(3, 2)` instead:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// device.set_default_order(ColMajor);
/// let a = rt::tensor_from_nested!([1, 2, 3], &device);
/// // broadcast (3, ) -> (3, 2) in col-major:
/// let result = a.to_broadcast(vec![3, 2]);
/// println!("{result}");
/// // [[ 1 1]
/// //  [ 2 2]
/// //  [ 3 3]]
/// ```
///
/// The alignment rule that decides which shapes broadcast into each other is documented once in
/// [`order_semantics`](crate::order_semantics).
///
/// # Tips on common compilation errors
///
/// You may encounter compilation errors related to shape types like:
///
/// ```compile_fail
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let input_array: Tensor<i32, _> = rt::asarray((0, &device));
/// let result = rt::broadcast_to(&input_array, [3]);
/// ```
///
/// ```text
/// error[E0271]: type mismatch resolving `<Vec<usize> as DimMaxAPI<[usize; 1]>>::Max == [usize; 1]`
///    --> src/main.rs:6:35
///     |
///   6 |     let result = rt::broadcast_to(&input_array, [3]);
///     |                  ---------------- ^^^^^^^^^^^^ expected `[usize; 1]`, found `Vec<usize>`
///     |                  |
///     |                  required by a bound introduced by this call
///     |
///     = note: expected array `[usize; 1]`
///               found struct `std::vec::Vec<usize>`
/// note: required by a bound in `broadcast_to`
///    --> rstsr-core/src/tensor/manipulation/broadcast.rs:613:31
///     |
/// 611 | pub fn to_broadcast<R, T, B, D, D2>(tensor: &TensorAny<R, T, B, D>, shape: D2) -> TensorView<'_, T, B, D2>
/// 612 | where
/// 613 |     D: DimAPI + DimMaxAPI<D2, Max = D2>,
///     |                               ^^^^^^^^ required by this bound in `to_broadcast`
/// ```
///
/// To resolve this, you are suggested to use [`IxD`] (`Vec<usize>`) to specify the shape, instead
/// of [`Ix<N>`] (`[usize; N]`), unless you are an advanced API caller to handle static-shape
/// tensors.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let input_array: Tensor<i32, _> = rt::asarray((0, &device));
/// let result = rt::broadcast_to(&input_array, vec![3]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `broadcast_to(x, /, shape)` ([`broadcast_to`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.broadcast_to.html))
/// - NumPy: `numpy.broadcast_to(array, shape, subok=False)` ([`numpy.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html))
/// - ndarray: [`ArrayBase::broadcast`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html#method.broadcast)
/// - RSTSR: `rt::to_broadcast(tensor, shape)` or `rt::broadcast_to(tensor, shape)`
///
/// # Panics
///
/// Panics if the tensor cannot be broadcast to exactly the given shape in the default order of
/// its device.
///
/// For a fallible version, use [`to_broadcast_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: [`numpy.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html)
/// - ndarray: [`ArrayBase::broadcast`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html#method.broadcast)
/// - Array-API: [`Broadcasting rules`](https://data-apis.org/array-api/latest/API_specification/broadcasting.html)
/// - NumPy: [`Broadcasting`](https://numpy.org/doc/stable/user/basics.broadcasting.html)
///
/// ## Related functions in RSTSR
///
/// - [`broadcast_arrays`]: Broadcasts any number of arrays against each other.
///
/// ## Variants of this function
///
/// - [`to_broadcast`] / [`to_broadcast_f`]: Non-consuming version.
/// - [`into_broadcast`] / [`into_broadcast_f`]: Consuming version.
/// - [`broadcast_to`] / [`broadcast_to_f`]: Aliases for [`to_broadcast`] / [`to_broadcast_f`] (name
///   of Python Array API standard).
/// - [`broadcast_into`] / [`broadcast_into_f`]: Aliases for [`into_broadcast`] /
///   [`into_broadcast_f`].
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::to_broadcast`] / [`TensorAny::to_broadcast_f`]
///   - [`TensorAny::into_broadcast`] / [`TensorAny::into_broadcast_f`]
///   - [`TensorAny::broadcast_to`]
pub fn to_broadcast<R, T, B, D, D2>(tensor: &TensorAny<R, T, B, D>, shape: D2) -> TensorView<'_, T, B, D2>
where
    D: DimAPI + DimMaxAPI<D2, Max = D2>,
    D2: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_broadcast_f(tensor.view(), shape).rstsr_unwrap()
}

/// Broadcasts an array to a specified shape.
///
/// See also [`to_broadcast`].
pub fn to_broadcast_f<R, T, B, D, D2>(tensor: &TensorAny<R, T, B, D>, shape: D2) -> Result<TensorView<'_, T, B, D2>>
where
    D: DimAPI + DimMaxAPI<D2, Max = D2>,
    D2: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_broadcast_f(tensor.view(), shape)
}

/// Broadcasts an array to a specified shape.
///
/// See also [`to_broadcast`].
pub fn into_broadcast<R, T, B, D, D2>(tensor: TensorAny<R, T, B, D>, shape: D2) -> TensorAny<R, T, B, D2>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI + DimMaxAPI<D2, Max = D2>,
    D2: DimAPI,
{
    into_broadcast_f(tensor, shape).rstsr_unwrap()
}

pub use into_broadcast as broadcast_into;
pub use into_broadcast_f as broadcast_into_f;
pub use to_broadcast as broadcast_to;
pub use to_broadcast_f as broadcast_to_f;

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// Broadcasts an array to a specified shape.
    ///
    /// See also [`to_broadcast`].
    pub fn to_broadcast<D2>(&self, shape: D2) -> TensorView<'_, T, B, D2>
    where
        D2: DimAPI,
        D: DimMaxAPI<D2, Max = D2>,
    {
        to_broadcast(self, shape)
    }

    /// Broadcasts an array to a specified shape.
    ///
    /// See also [`to_broadcast`].
    pub fn broadcast_to<D2>(&self, shape: D2) -> TensorView<'_, T, B, D2>
    where
        D2: DimAPI,
        D: DimMaxAPI<D2, Max = D2>,
    {
        broadcast_to(self, shape)
    }

    /// Broadcasts an array to a specified shape.
    ///
    /// See also [`to_broadcast`].
    pub fn to_broadcast_f<D2>(&self, shape: D2) -> Result<TensorView<'_, T, B, D2>>
    where
        D2: DimAPI,
        D: DimMaxAPI<D2, Max = D2>,
    {
        to_broadcast_f(self, shape)
    }

    /// Broadcasts an array to a specified shape.
    ///
    /// See also [`to_broadcast`].
    pub fn into_broadcast<D2>(self, shape: D2) -> TensorAny<R, T, B, D2>
    where
        D2: DimAPI,
        D: DimMaxAPI<D2, Max = D2>,
    {
        into_broadcast(self, shape)
    }

    /// Broadcasts an array to a specified shape.
    ///
    /// See also [`to_broadcast`].
    pub fn into_broadcast_f<D2>(self, shape: D2) -> Result<TensorAny<R, T, B, D2>>
    where
        D2: DimAPI,
        D: DimMaxAPI<D2, Max = D2>,
    {
        into_broadcast_f(self, shape)
    }
}

/* #endregion */
