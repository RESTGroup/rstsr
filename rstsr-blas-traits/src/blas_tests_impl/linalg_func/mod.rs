mod func_c64;
mod func_f64;

use crate::DeviceBLAS;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::*;

/// The tensor on the host (`DeviceCpuSerial`), owned, contiguous in the
/// device's default order: one device read on a device backend, a copy on a
/// CPU device. The tests read and edit a result through it.
pub(crate) fn host<'a, T, R, D>(t: &'a TensorAny<R, T, DeviceBLAS, D>) -> Tensor<T, DeviceCpuSerial, D>
where
    T: Clone + Send + Sync + 'static,
    D: DimAPI,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>,
    DeviceBLAS: DeviceStorageAPI<T> + DeviceChangeAPI<'a, DeviceCpuSerial, R, T, D>,
    <DeviceBLAS as DeviceChangeAPI<'a, DeviceCpuSerial, R, T, D>>::ReprTo: DataIntoCowAPI<'a>,
{
    let mut cpu = DeviceCpuSerial::default();
    cpu.set_default_order(t.storage().device().default_order());
    let host = DeviceChangeAPI::to_device(t, &cpu).rstsr_unwrap();
    host.into_contig(cpu.default_order())
}

/// The tensor on the host, contiguous in `RowMajor`: for comparisons against
/// fixture data and literals, which are row-major whatever the device order.
pub(crate) fn host_row_major<'a, T, R, D>(t: &'a TensorAny<R, T, DeviceBLAS, D>) -> Tensor<T, DeviceCpuSerial, D>
where
    T: Clone + Send + Sync + 'static,
    D: DimAPI,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>,
    DeviceBLAS: DeviceStorageAPI<T> + DeviceChangeAPI<'a, DeviceCpuSerial, R, T, D>,
    <DeviceBLAS as DeviceChangeAPI<'a, DeviceCpuSerial, R, T, D>>::ReprTo: DataIntoCowAPI<'a>,
{
    // read back directly in `RowMajor`: `host()` would contiguify in the device
    // order first, a second host copy on a column-major device
    let cpu = DeviceCpuSerial::default();
    let host = DeviceChangeAPI::to_device(t, &cpu).rstsr_unwrap();
    host.into_contig(RowMajor)
}

/// The whole backend buffer of a tensor as a host `Vec<T>`: on a host device
/// the storage clone `raw().to_vec()` gives, on a memory device a copy of it.
pub(crate) fn raw_vec<T, R, D>(t: &TensorAny<R, T, DeviceBLAS, D>) -> Vec<T>
where
    R: DataAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    DeviceBLAS: DeviceToCpuAPI<T>,
{
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

/// The `usize` values of a result (`perm`, `piv`, ...) as host values.
pub(crate) fn perm_vec<'a, R, D>(t: &'a TensorAny<R, usize, DeviceBLAS, D>) -> Vec<usize>
where
    D: DimAPI,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<usize>>::Raw>,
    DeviceBLAS: DeviceStorageAPI<usize> + DeviceChangeAPI<'a, DeviceCpuSerial, R, usize, D>,
    <DeviceBLAS as DeviceChangeAPI<'a, DeviceCpuSerial, R, usize, D>>::ReprTo: DataIntoCowAPI<'a>,
{
    host_row_major(t).raw().to_vec()
}

/// The `usize` values of a result as host `f64` values, for `fingerprint`.
pub(crate) fn perm_vec_f64<'a, R, D>(t: &'a TensorAny<R, usize, DeviceBLAS, D>) -> Tensor<f64, DeviceCpuSerial, D>
where
    D: DimAPI,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<usize>>::Raw>,
    DeviceBLAS: DeviceStorageAPI<usize> + DeviceChangeAPI<'a, DeviceCpuSerial, R, usize, D>,
    <DeviceBLAS as DeviceChangeAPI<'a, DeviceCpuSerial, R, usize, D>>::ReprTo: DataIntoCowAPI<'a>,
{
    host_row_major(t).map(|&v| v as f64)
}

/// Shape of a stack in the axis convention of the device order `order`
/// (matrix axes last under `RowMajor`, first under `ColMajor`).
pub(crate) fn stacked(batch: &[usize], inner: &[usize], order: FlagOrder) -> Vec<usize> {
    match order {
        RowMajor => [batch, inner].concat(),
        ColMajor => [inner, batch].concat(),
    }
}

/// A stack of logical shape [`stacked`]`(batch, inner, order)` holding the
/// C-ordered data `v`, stored contiguously in the memory order `stored`
/// (`RowMajor`: C-contiguous, `ColMajor`: Fortran-contiguous). The matrix
/// slices are in order for a device exactly when `stored` is the device order.
pub(crate) fn stack_tensor<T>(
    v: &[T],
    batch: &[usize],
    inner: &[usize],
    order: FlagOrder,
    stored: FlagOrder,
    device: &DeviceBLAS,
) -> Tensor<T, DeviceBLAS, IxD>
where
    T: Clone + Send + Sync + 'static,
    <DeviceBLAS as DeviceRawAPI<T>>::Raw: Clone,
    DeviceBLAS: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, IxD>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let stack = rt::asarray((v.to_vec(), stacked(batch, inner, order).c(), device));
    match stored {
        RowMajor => stack,
        ColMajor => stack.into_contig(ColMajor),
    }
}

/// The triangle a factor with the flag `uplo` fills, on the host.
pub(crate) fn called_triangle<'a, T, R>(
    t: &'a TensorAny<R, T, DeviceBLAS, Ix2>,
    uplo: FlagUpLo,
) -> Tensor<T, DeviceCpuSerial, Ix2>
where
    T: num::Num + Clone + Copy + Send + Sync + 'static,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    DeviceBLAS: DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, Ix2, Ix2>,
{
    let t = host(t);
    match uplo {
        Lower => rt::tril((&t, 0)),
        Upper => rt::triu((&t, 0)),
    }
}

/// The triangle a factor with the flag `uplo` leaves, as row-major host values.
pub(crate) fn other_triangle<'a, T, R>(t: &'a TensorAny<R, T, DeviceBLAS, Ix2>, uplo: FlagUpLo) -> Vec<T>
where
    T: num::Num + Clone + Copy + Send + Sync + 'static,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    DeviceBLAS: DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, Ix2, Ix2>,
{
    let t = host_row_major(t);
    match uplo {
        Lower => rt::triu((&t, 1)),
        Upper => rt::tril((&t, -1)),
    }
    .into_contig(RowMajor)
    .raw()
    .clone()
}

/// Row-major `n x n` leading principal block of a `full x full` matrix.
pub(crate) fn leading_block<T: Copy>(flat: &[T], n: usize, full: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        out.extend_from_slice(&flat[i * full..i * full + n]);
    }
    out
}

/// Whether the device implements left and both-sided standard eigenvectors.
#[allow(dead_code)]
pub(crate) fn eig_left_supported() -> bool {
    true
}

/// Whether the device implements the generalized eigenvalue problem.
#[allow(dead_code)]
pub(crate) fn eig_generalized_supported() -> bool {
    true
}

/// Whether the device solves the standard `eig`/`eigvals` at all: a device
/// whose runtime lacks the route skips those bodies instead of failing (the
/// CUDA roots answer with the driver's own availability query).
#[allow(dead_code)]
pub(crate) fn eig_standard_supported() -> bool {
    true
}

/// Whether an in-order mutable input is overwritten by the driver call.
/// Callers must treat the buffer as scratch either way.
#[allow(dead_code)]
pub(crate) fn eig_mutable_input_destroyed() -> bool {
    true
}
