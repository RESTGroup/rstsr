mod func_c64;
mod func_f64;

use crate::DeviceBLAS;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::*;

/// The tensor on the host (`DeviceCpuSerial`), row-major and owned: one
/// device read on a device backend, a copy on a CPU device. The tests read
/// and edit a result through it.
pub(crate) fn host<'a, T, R, D>(t: &'a TensorAny<R, T, DeviceBLAS, D>) -> Tensor<T, DeviceCpuSerial, D>
where
    T: Clone + Copy + Send + Sync + 'static,
    R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    DeviceBLAS: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    rt::asarray((v, contig.layout().clone(), &DeviceCpuSerial::default())).into_dim::<D>()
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
    let t = host(t);
    match uplo {
        Lower => rt::triu((&t, 1)),
        Upper => rt::tril((&t, -1)),
    }
    .raw()
    .clone()
}
