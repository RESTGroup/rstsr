//! HIP development tests: HIP-specific numeric refusals, the complex-f32 eigh manifest
//! regression, and the GEMM workspace selection.

use rstsr::prelude::*;
use rstsr_hip::prelude_dev::*;

/// Skip the current test when no HIP device is visible.
macro_rules! require_hip {
    () => {
        if !::rstsr_hip::registry::is_available() {
            eprintln!("skipping: no HIP device visible");
            return;
        }
    };
}

/// Row-major host values of a tensor (the house D2H gather).
pub(crate) fn host_nd<'a, T, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    T: Clone + Send + Sync + 'static,
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

mod test_eigh_manifest;
mod test_gemm_workspace;
#[cfg(feature = "hiptensor")]
mod test_hiptensor;
mod test_linalg_refusals;
mod test_multi_device;
