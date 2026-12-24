//! HIP development tests: HIP-specific numeric refusals, the complex-f32 eigh manifest
//! regression, standard-eig hardware contracts, the GEMM workspace selection, the hipTensor
//! baseline probe and the two-GPU ordinal/copy tests — plus the shared device development
//! modules symlinked from
//! `rstsr-cuda/tests/entry_develop` (see `tests/README.md` for the included/excluded matrix).

use rstsr::prelude::*;
use rstsr_hip::prelude_dev::*;

/// Crate-neutral alias of this crate's backend, so development-test modules can be
/// shared with sibling device crates by symlink (`crate::backend::...`).
pub(crate) use rstsr_hip as backend;

/// The facade's `rt` module of this backend (`rt::cuda` on CUDA, `rt::hip` on HIP).
pub(crate) use rstsr::prelude::hip as rt_backend;

/// The device label this backend prints in `Display` (`hip:<ordinal>`).
pub(crate) const DEVICE_LABEL: &str = "hip";

/// The toolkit ABI family used to pin measured toolkit behavior in shared tests.
pub(crate) const ABI_FAMILY: &str = ::rstsr_hip::hiprc::ABI_FAMILY;

/// Whether `solve_symmetric` (f64 SYSV) accepts a right-hand side on this backend
/// (hipSOLVER's `Xsytrs` returns NaN, so HIP refuses it; see `tests/README.md`).
pub(crate) const F64_SYSV_SOLVE_SUPPORTED: bool = false;

/// Skip the current test when no device of this backend is visible.
macro_rules! require_device {
    () => {
        if !crate::backend::registry::is_available() {
            eprintln!("skipping: no device visible");
            return;
        }
    };
}

/// Skip the current test unless the visible runtime exports the generic
/// `Xgeev` route, the read-only query the GEEV driver itself makes.
macro_rules! require_geev {
    () => {
        require_device!();
        if !crate::backend::cusolver_wrap::geev_available() {
            eprintln!("skipping: the runtime has no generic Xgeev route (hipSOLVER)");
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

/// The live-buffer count of the `alloc_trace` witness.
#[cfg(feature = "alloc_trace")]
pub(crate) fn witness_live() -> isize {
    crate::backend::buffer::alloc_trace_delta()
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

// shared modules (symlinked from rstsr-cuda/tests/entry_develop)
mod test_allclose;
mod test_device_basic;
mod test_host_read;
mod test_indexing;
mod test_isin;
mod test_kernels;
mod test_linalg_builders;
mod test_linalg_eig;
mod test_linalg_entries;
mod test_linalg_lstsq;
mod test_matmul_forms;
mod test_matmul_naive;
mod test_matmul_tiled;
mod test_ops_wave;
mod test_pinned;
mod test_reduce_complex;
mod test_reduce_integer;
mod test_searching;
mod test_sorting;
mod test_tri;
mod test_unique;

// HIP-owned modules
mod test_eigh_manifest;
mod test_gemm_workspace;
#[cfg(feature = "hiptensor")]
mod test_hiptensor;
mod test_linalg_lstsq_policy;
mod test_linalg_nonfinite;
mod test_linalg_refusals;
mod test_linalg_symmetric_coverage;
mod test_multi_device;
mod test_symmetric_solve_f32_c32;
