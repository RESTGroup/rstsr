//! CUDA development tests: device plumbing, kernels, matmul/einsum drivers, pinned memory and
//! elementwise families. These are backend/hardware checks written while developing the CUDA
//! backend, not the shared `core_func` conformance body; add new CUDA development tests here.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

/// Skip the current test when no CUDA device is visible.
macro_rules! require_cuda {
    () => {
        if !::rstsr_cuda::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
    };
}

/// Skip the current test unless the visible runtime exports the generic
/// `Xgeev` route (CUDA 12.6 Update 2, cuSOLVER 11.7, or newer; an older
/// runtime declines every call), the read-only query the GEEV driver itself
/// makes.
macro_rules! require_cuda_geev {
    () => {
        if !::rstsr_cuda::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
        if !::rstsr_cuda::cusolver_wrap::geev_available() {
            eprintln!("skipping: the runtime has no generic Xgeev route (CUDA 12.6 Update 2 / cuSOLVER 11.7 or newer)");
            return;
        }
    };
}

/// Row-major host values of a tensor (the house D2H gather): position
/// `i * ncol + j` is the logical element `(i, j)`.
pub(crate) fn host_nd<'a, T, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    T: Clone + Send + Sync + 'static,
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    // a contiguous view may borrow the whole storage: keep only its window
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

/// The live-buffer count of the `alloc_trace` witness.
#[cfg(feature = "alloc_trace")]
pub(crate) fn witness_live() -> isize {
    rstsr_cuda::buffer::alloc_trace_delta()
}

/// One cell of the ownership witness: the live-buffer count changes by
/// `expected` across `expr`; the result is read alive, then dropped.
#[cfg(feature = "alloc_trace")]
macro_rules! witness {
    ($expected:expr, $msg:expr, $expr:expr) => {{
        let before = $crate::witness_live();
        let out = $expr;
        assert_eq!($crate::witness_live() - before, $expected, $msg);
        drop(out);
    }};
}

mod test_allclose;
mod test_cutensor_wrap;
mod test_device_basic;
mod test_einsum;
mod test_host_read;
mod test_kernel_public_api;
mod test_kernels;
mod test_linalg_builders;
mod test_linalg_eig;
mod test_linalg_entries;
mod test_linalg_policy;
mod test_matmul_capabilities;
mod test_matmul_forms;
mod test_matmul_naive;
mod test_matmul_policy;
mod test_matmul_tiled;
mod test_matmul_workspace;
mod test_ops_wave;
mod test_path_parity;
mod test_pinned;
mod test_reduce_complex;
mod test_reduce_integer;
mod test_statement_parity;
mod test_tri;
