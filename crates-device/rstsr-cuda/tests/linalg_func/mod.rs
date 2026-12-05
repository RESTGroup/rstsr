//! The shared linalg conformance body
//! (`rstsr-blas-traits/src/blas_tests_impl/linalg_func`), selected to the
//! entries CUDA implements.
//!
//! `func_f64/solve_triangular.rs`, `func_c64/cholesky.rs` and
//! `func_c64/solve_triangular.rs` are symlinks to the shared sources. The other
//! five files are copies adapted where the body uses host-only idioms: element
//! indexing (`c[[i, j]]` would be one synchronization per element here),
//! `raw().as_ptr()`/`raw().to_vec()`, `asarray` of a host slice, the
//! `solve_general`/`solve_symmetric` oracles (not implemented on CUDA), and
//! the error the CPU raises for a non-positive-definite input (CUDA
//! NaN-fills and records it by default).

mod func_c64;
mod func_f64;

pub use crate::DeviceBLAS;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

/// Row-major host values of a tensor (one device read).
pub(crate) fn host_nd<'a, T, R, D>(t: &TensorAny<R, T, DeviceBLAS, D>) -> Vec<T>
where
    T: rstsr_cuda::dtype::CudaDType + Copy + Send + Sync + 'static,
    R: DataAPI<Data = CudaBuffer<T>> + DataIntoCowAPI<'a>,
    D: DimAPI,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

/// The rows of a matrix as host values (one device read).
pub(crate) fn host_rows<'a, T, R>(m: &TensorAny<R, T, DeviceBLAS, Ix2>) -> Vec<Vec<T>>
where
    T: rstsr_cuda::dtype::CudaDType + Copy + Send + Sync + 'static,
    R: DataAPI<Data = CudaBuffer<T>> + DataIntoCowAPI<'a>,
{
    let ncols = m.shape()[1];
    host_nd(m).chunks(ncols.max(1)).map(<[T]>::to_vec).collect()
}
