//! Device conversion for tensors: transfer a tensor's data to another device
//! (see [`TensorDeviceChangeAPI`]).
//!
//! The transfer itself is implemented by the device pair, so whether elements
//! are copied, moved, or re-homed is a property of the source and target
//! devices, not of the tensor kind.

use crate::prelude_dev::*;

#[allow(clippy::type_complexity)]
/// API trait for changing the device of a tensor.
///
/// The three forms differ in what they consume and what they return; the device pair decides how
/// the elements move:
///
/// - [`TensorDeviceChangeAPI::change_device`]: consumes the tensor; the representation of the
///   result is the device pair's `Repr` (the same kind as the input for a conversion inside one
///   device family, an owned buffer on the target device for a transfer);
/// - [`TensorDeviceChangeAPI::into_device`]: consumes the tensor and always returns an owned tensor
///   on the target device;
/// - [`TensorDeviceChangeAPI::to_device`]: borrows the tensor; the result is the device pair's
///   `ReprTo` (a view of the source for a conversion inside one device family, an owned copy on the
///   target device for a transfer).
///
/// The dimensionality of the tensor is preserved. Logical values are preserved as well; whether
/// the memory layout is preserved, and whether elements are copied or the buffer is re-homed, is
/// decided by the device implementation, not by a same-device check: a conversion inside one
/// device family re-homes the same buffer (the CPU serial device keeps the input layout and
/// representation in [`TensorDeviceChangeAPI::change_device`]), while a transfer to another device
/// family copies the data into a buffer owned by the target device. One exception is a CUDA to
/// CUDA conversion across GPU ordinals: the representation cannot be kept, so
/// [`TensorDeviceChangeAPI::change_device`] rejects it, while
/// [`TensorDeviceChangeAPI::into_device`] and [`TensorDeviceChangeAPI::to_device`] copy into a
/// buffer on the target ordinal.
///
/// The result layout never follows the target device default order: it is the input layout, or,
/// for `into_device` on a host device pair whose layout does not cover the storage, the gathered
/// [`TensorIterOrder::K`] layout. Note that a device's default order is part of its identity
/// ([`DeviceBaseAPI::same_device`] compares it), so two handles of the same device type with
/// different default orders are not the same device.
pub trait TensorDeviceChangeAPI<'l, BOut>
where
    BOut: DeviceRawAPI<Self::Type>,
{
    type Repr;
    type ReprTo;
    type Type;
    type Dim: DimAPI;

    /// Changes the device of the tensor using the device pair's result representation (fallible).
    ///
    /// See also [`TensorDeviceChangeAPI::change_device`].
    fn change_device_f(self, device: &BOut) -> Result<TensorAny<Self::Repr, Self::Type, BOut, Self::Dim>>;

    /// Converts the tensor into an owned tensor on the target device (fallible).
    ///
    /// See also [`TensorDeviceChangeAPI::into_device`].
    fn into_device_f(self, device: &BOut) -> Result<TensorAny<DataOwned<BOut::Raw>, Self::Type, BOut, Self::Dim>>;

    /// Borrows the tensor and converts it to the target device (fallible).
    ///
    /// See also [`TensorDeviceChangeAPI::to_device`].
    fn to_device_f(&'l self, device: &BOut) -> Result<TensorAny<Self::ReprTo, Self::Type, BOut, Self::Dim>>;

    /// Changes the device of the tensor using the device pair's result representation.
    ///
    /// Consumes the tensor and returns a tensor on `device` whose representation is the device
    /// pair's `Repr`: a conversion inside one device family re-homes the same buffer and keeps the
    /// input representation, while a transfer to another device family copies into a buffer owned
    /// by the target device. A CUDA conversion across GPU ordinals is rejected, because the
    /// representation cannot be kept; use [`TensorDeviceChangeAPI::into_device`], which copies.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Panics
    ///
    /// - Panics if the device implementation rejects the conversion.
    ///
    /// For a fallible version, use [`TensorDeviceChangeAPI::change_device_f`].
    fn change_device(self, device: &BOut) -> TensorAny<Self::Repr, Self::Type, BOut, Self::Dim>
    where
        Self: Sized,
    {
        self.change_device_f(device).rstsr_unwrap()
    }

    /// Converts the tensor into an owned tensor on the target device.
    ///
    /// Consumes the tensor and returns an owned tensor on `device`; the device implementation
    /// decides whether the input is moved or gathered into a fresh buffer. A CUDA conversion
    /// across GPU ordinals copies into a new buffer on the target ordinal.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Panics
    ///
    /// - Panics if the device implementation rejects the conversion.
    ///
    /// For a fallible version, use [`TensorDeviceChangeAPI::into_device_f`].
    fn into_device(self, device: &BOut) -> TensorAny<DataOwned<BOut::Raw>, Self::Type, BOut, Self::Dim>
    where
        Self: Sized,
    {
        self.into_device_f(device).rstsr_unwrap()
    }

    /// Borrows the tensor and converts it to the target device.
    ///
    /// Returns a tensor on `device` whose representation is the device pair's `ReprTo`; the input
    /// is only borrowed. For a conversion inside one device family this is a view of the source
    /// buffer, while a transfer to another device family returns an owned copy on the target
    /// device; a CUDA conversion across GPU ordinals copies as well.
    ///
    /// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
    ///
    /// # Panics
    ///
    /// - Panics if the device implementation rejects the conversion.
    ///
    /// For a fallible version, use [`TensorDeviceChangeAPI::to_device_f`].
    fn to_device(&'l self, device: &BOut) -> TensorAny<Self::ReprTo, Self::Type, BOut, Self::Dim> {
        self.to_device_f(device).rstsr_unwrap()
    }
}

impl<'a, R, T, B, D, BOut> TensorDeviceChangeAPI<'a, BOut> for TensorAny<R, T, B, D>
where
    B: DeviceRawAPI<T> + DeviceChangeAPI<'a, BOut, R, T, D>,
    BOut: DeviceRawAPI<T>,
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
{
    type Repr = B::Repr;
    type ReprTo = B::ReprTo;
    type Type = T;
    type Dim = D;

    fn change_device_f(self, device: &BOut) -> Result<TensorAny<B::Repr, T, BOut, D>> {
        B::change_device(self, device)
    }

    fn into_device_f(self, device: &BOut) -> Result<Tensor<T, BOut, D>> {
        B::into_device(self, device)
    }

    fn to_device_f(&'a self, device: &BOut) -> Result<TensorAny<B::ReprTo, Self::Type, BOut, Self::Dim>> {
        B::to_device(self, device)
    }
}

/// API trait for changing the device of a tensor; mirrors [`TensorDeviceChangeAPI`].
///
/// No device in this workspace implements this trait yet; the method summaries link to the
/// corresponding [`TensorDeviceChangeAPI`] methods, which carry the full contract.
#[allow(clippy::type_complexity)]
pub trait TensorChangeFromDevice<'l, BOut>
where
    BOut: DeviceRawAPI<Self::Type>,
{
    type Repr;
    type ReprTo;
    type Type;
    type Dim: DimAPI;

    /// Changes the device of the tensor using the device pair's result representation (fallible).
    ///
    /// See also [`TensorDeviceChangeAPI::change_device_f`].
    fn change_device_f(self, device: &BOut) -> Result<TensorAny<Self::Repr, Self::Type, BOut, Self::Dim>>;

    /// Converts the tensor into an owned tensor on the target device (fallible).
    ///
    /// See also [`TensorDeviceChangeAPI::into_device_f`].
    fn into_device_f(self, device: &BOut) -> Result<TensorAny<DataOwned<BOut::Raw>, Self::Type, BOut, Self::Dim>>;

    /// Borrows the tensor and converts it to the target device (fallible).
    ///
    /// See also [`TensorDeviceChangeAPI::to_device_f`].
    fn to_device_f(&'l self, device: &BOut) -> Result<TensorAny<Self::ReprTo, Self::Type, BOut, Self::Dim>>;

    /// Changes the device of the tensor using the device pair's result representation.
    ///
    /// See also [`TensorDeviceChangeAPI::change_device`].
    fn change_device(self, device: &BOut) -> TensorAny<Self::Repr, Self::Type, BOut, Self::Dim>
    where
        Self: Sized,
    {
        self.change_device_f(device).rstsr_unwrap()
    }

    /// Converts the tensor into an owned tensor on the target device.
    ///
    /// See also [`TensorDeviceChangeAPI::into_device`].
    fn into_device(self, device: &BOut) -> TensorAny<DataOwned<BOut::Raw>, Self::Type, BOut, Self::Dim>
    where
        Self: Sized,
    {
        self.into_device_f(device).rstsr_unwrap()
    }

    /// Borrows the tensor and converts it to the target device.
    ///
    /// See also [`TensorDeviceChangeAPI::to_device`].
    fn to_device(&'l self, device: &BOut) -> TensorAny<Self::ReprTo, Self::Type, BOut, Self::Dim> {
        self.to_device_f(device).rstsr_unwrap()
    }
}
