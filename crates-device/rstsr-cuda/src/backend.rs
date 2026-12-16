//! Backend names and environment-variable prefixes shared by the runtime messages.
//!
//! The shared sources are compiled as both `rstsr-cuda` and `rstsr-hip`; user-facing
//! diagnostics name the active backend rather than the CUDA spelling.

#[cfg(rstsr_hip)]
mod names {
    #[allow(dead_code)]
    pub(crate) const BACKEND: &str = "HIP";
    pub(crate) const BACKEND_LOWER: &str = "hip";
    pub(crate) const ENV_PREFIX: &str = "RSTSR_HIP";
    pub(crate) const BLAS: &str = "hipBLAS";
    pub(crate) const BLASLT: &str = "hipBLASLt";
    pub(crate) const SOLVER: &str = "hipSOLVER";
    pub(crate) const TENSOR: &str = "hipTensor";
    pub(crate) const LIBBLAS: &str = "libhipblas";
    pub(crate) const LIBBLASLT: &str = "libhipblasLt";
    pub(crate) const LIBSOLVER: &str = "libhipsolver";
    #[allow(dead_code)]
    pub(crate) const LIBTENSOR: &str = "libhiptensor";
    pub(crate) const BLAS_LOWER: &str = "hipblas";
    pub(crate) const SOLVER_LOWER: &str = "hipsolver";
    pub(crate) const TENSOR_LOWER: &str = "hiptensor";
    pub(crate) const BLAS_UNAVAILABLE: &str = "hipblas: hipBLAS is not available on this device";
    pub(crate) const SOLVER_UNAVAILABLE: &str = "hipsolver: hipSOLVER is not available on this device";
    pub(crate) const TENSOR_NOT_LOADABLE: &str =
        "libhiptensor is not loadable on this machine or the baseline f32 contraction plan probe failed (no fallback engine)";
    pub(crate) const NO_BLAS_DEVICE: &str = "libhipblas is not available on this device";
    pub(crate) const NO_SOLVER_DEVICE: &str = "libhipsolver is not available on this device";
    pub(crate) const NO_TENSOR_LIB: &str = "libhiptensor is not loadable on this machine";
    #[allow(dead_code)]
    pub(crate) const TENSOR_BINDINGS_OFF: &str = "hipTensor bindings are not enabled for this HIP pin";
    pub(crate) const SERVED_BLAS3: &str = "served by the typed hipBLAS entries with the handle math mode";
    pub(crate) const SERVED_SOLVER: &str = "served by the hipSOLVER drivers with the handle math mode";
    pub(crate) const SERVED_TENSOR: &str = "served by the hipTensor contraction with the gate's compute descriptor";
    pub(crate) const TENSOR_DESC_MISSING: &str = "the loaded libhiptensor does not export this compute descriptor";
    pub(crate) const NO_GEMM_PROBLEM: &str = "no hipBLAS problem for this type triple";
    pub(crate) const NO_GEMM_COMPUTE: &str = "no hipBLAS compute type for this type triple";
    pub(crate) const DRIVER_NOTE_LT: &str = "served by the hipBLASLt driver with the plan's compute descriptor";
    pub(crate) const DRIVER_NOTE_EX: &str = "served by the hipBLAS GemmEx driver with the plan's compute type";
    pub(crate) const DRIVER_NOTE_CLASSIC: &str =
        "served by the classic typed hipBLAS gemm entry with the handle math mode";
    pub(crate) const NO_LT_ALGO_AFTER_OOM: &str = "no hipBLASLt algorithm fits after workspace OOM shrink";
    pub(crate) const NO_EMULATION_DESC: &str = "the loaded libhipblasLt does not export the emulation descriptor";
    #[allow(dead_code)]
    pub(crate) const NO_ALGO_CAP: &str = "the loaded libhipblasLt does not export the algorithm capability query";
    pub(crate) const NO_EMULATION_DESC_ATTRS: &str =
        "the loaded libhipblasLt does not export the emulation descriptor attributes";
    pub(crate) const NO_LT_DESC_CREATE: &str = "the loaded libhipblasLt does not export hipblasLtMatmulDescCreate";
    pub(crate) const NO_LT_SET_ATTR: &str = "the loaded libhipblasLt does not export hipblasLtMatmulDescSetAttribute";
    pub(crate) const NO_BLAS_SET_MATH_MODE: &str = "the loaded libhipblas does not export hipblasSetMathMode";
    pub(crate) const TENSOR_PERFORMANT_WHY: &str =
        "hipTensor has no performant strategy; use the Effective policy instead";
    pub(crate) const SOLVER_XHETRF_MISSING: &str =
        "hipsolver: the Hermitian (complex) factorization needs `hipsolverDnXhetrf`, which this hipSOLVER \
         library does not export; the legacy `?sytrf` factors the symmetric matrix, not the Hermitian one";
    pub(crate) const CACHE_SUBDIR: &str = "hip";
    pub(crate) const PINNED_PREFIX: &str = "hip-pinned";
}

#[cfg(not(rstsr_hip))]
mod names {
    #[allow(dead_code)]
    pub(crate) const BACKEND: &str = "CUDA";
    pub(crate) const BACKEND_LOWER: &str = "cuda";
    pub(crate) const ENV_PREFIX: &str = "RSTSR_CUDA";
    pub(crate) const BLAS: &str = "cuBLAS";
    pub(crate) const BLASLT: &str = "cuBLASLt";
    pub(crate) const SOLVER: &str = "cuSOLVER";
    pub(crate) const TENSOR: &str = "cuTENSOR";
    pub(crate) const LIBBLAS: &str = "libcublas";
    pub(crate) const LIBBLASLT: &str = "libcublasLt";
    pub(crate) const LIBSOLVER: &str = "libcusolver";
    #[allow(dead_code)]
    pub(crate) const LIBTENSOR: &str = "libcutensor";
    pub(crate) const BLAS_LOWER: &str = "cublas";
    pub(crate) const SOLVER_LOWER: &str = "cusolver";
    pub(crate) const TENSOR_LOWER: &str = "cutensor";
    pub(crate) const BLAS_UNAVAILABLE: &str = "cublas: cuBLAS is not available on this device";
    pub(crate) const SOLVER_UNAVAILABLE: &str = "cusolver: cuSOLVER is not available on this device";
    pub(crate) const TENSOR_NOT_LOADABLE: &str = "libcutensor is not loadable on this machine (no fallback engine)";
    pub(crate) const NO_BLAS_DEVICE: &str = "libcublas is not available on this device";
    pub(crate) const NO_SOLVER_DEVICE: &str = "libcusolver is not available on this device";
    pub(crate) const NO_TENSOR_LIB: &str = "libcutensor is not loadable on this machine";
    #[allow(dead_code)]
    pub(crate) const TENSOR_BINDINGS_OFF: &str = "cuTENSOR bindings are not enabled for this CUDA pin";
    pub(crate) const SERVED_BLAS3: &str = "served by the typed cuBLAS entries with the handle math mode";
    pub(crate) const SERVED_SOLVER: &str = "served by the cuSOLVER drivers with the handle math mode";
    pub(crate) const SERVED_TENSOR: &str = "served by the cuTENSOR contraction with the gate's compute descriptor";
    pub(crate) const TENSOR_DESC_MISSING: &str = "the loaded libcutensor does not export this compute descriptor";
    pub(crate) const NO_GEMM_PROBLEM: &str = "no cuBLAS problem for this type triple";
    pub(crate) const NO_GEMM_COMPUTE: &str = "no cuBLAS compute type for this type triple";
    pub(crate) const DRIVER_NOTE_LT: &str = "served by the cublasLt driver with the plan's compute descriptor";
    pub(crate) const DRIVER_NOTE_EX: &str = "served by the cublasGemmEx driver with the plan's compute type";
    pub(crate) const DRIVER_NOTE_CLASSIC: &str = "served by the classic typed gemm entry with the handle math mode";
    pub(crate) const NO_LT_ALGO_AFTER_OOM: &str = "no cuBLASLt algorithm fits after workspace OOM shrink";
    pub(crate) const NO_EMULATION_DESC: &str = "the loaded libcublasLt does not export the emulation descriptor";
    pub(crate) const NO_ALGO_CAP: &str = "the loaded libcublasLt does not export the algorithm capability query";
    pub(crate) const NO_EMULATION_DESC_ATTRS: &str =
        "the loaded libcublasLt does not export the emulation descriptor attributes";
    pub(crate) const NO_LT_DESC_CREATE: &str = "the loaded libcublasLt does not export cublasLtMatmulDescCreate";
    pub(crate) const NO_LT_SET_ATTR: &str = "the loaded libcublasLt does not export cublasLtMatmulDescSetAttribute";
    pub(crate) const NO_BLAS_SET_MATH_MODE: &str = "the loaded libcublas does not export cublasSetMathMode";
    pub(crate) const TENSOR_PERFORMANT_WHY: &str =
        "cuTENSOR has no performant strategy; spell it [Emulated, Effective] to emulate where possible \
         and run native otherwise";
    pub(crate) const SOLVER_XHETRF_MISSING: &str =
        "cusolver: the Hermitian (complex) factorization needs `cusolverDnXhetrf` (CUDA 13.4), \
         which this cuSOLVER library does not export; the legacy `?sytrf` factors the symmetric \
         matrix, not the Hermitian one";
    pub(crate) const CACHE_SUBDIR: &str = "cuda";
    pub(crate) const PINNED_PREFIX: &str = "cuda-pinned";
}

pub(crate) use names::*;

/// The active backend's environment variable name for a suffix (`ARCH`, `LOG`, ...).
pub(crate) fn env_name(suffix: &str) -> String {
    format!("{ENV_PREFIX}_{suffix}")
}

#[cfg(rstsr_hip)]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_diagnostics_name_hip() {
        assert_eq!(BACKEND, "HIP");
        assert_eq!(ENV_PREFIX, "RSTSR_HIP");
        assert_eq!(TENSOR, "hipTensor");
        assert_eq!(LIBTENSOR, "libhiptensor");
        assert_eq!(SOLVER, "hipSOLVER");
        assert_eq!(LIBSOLVER, "libhipsolver");
        assert_eq!(BLAS, "hipBLAS");
        assert_eq!(LIBBLAS, "libhipblas");
        assert_eq!(PINNED_PREFIX, "hip-pinned");
        assert_eq!(CACHE_SUBDIR, "hip");
        assert!(!TENSOR_PERFORMANT_WHY.contains("Emulated, Effective"), "{TENSOR_PERFORMANT_WHY}");
    }
}

#[cfg(not(rstsr_hip))]
#[cfg(test)]
mod cuda_tests {
    use super::names::*;

    // Pin the CUDA diagnostics byte-for-byte: sharing with HIP must not churn them.
    #[test]
    fn cuda_diagnostics_are_unchanged() {
        assert_eq!(BACKEND, "CUDA");
        assert_eq!(ENV_PREFIX, "RSTSR_CUDA");
        assert_eq!(TENSOR, "cuTENSOR");
        assert_eq!(LIBTENSOR, "libcutensor");
        assert_eq!(SOLVER, "cuSOLVER");
        assert_eq!(LIBSOLVER, "libcusolver");
        assert_eq!(TENSOR_NOT_LOADABLE, "libcutensor is not loadable on this machine (no fallback engine)");
        assert_eq!(
            TENSOR_PERFORMANT_WHY,
            "cuTENSOR has no performant strategy; spell it [Emulated, Effective] to emulate where \
             possible and run native otherwise"
        );
        assert_eq!(PINNED_PREFIX, "cuda-pinned");
        assert_eq!(CACHE_SUBDIR, "cuda");
    }
}
