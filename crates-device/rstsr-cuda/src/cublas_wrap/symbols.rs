//! The cuBLAS and cuBLASLt entries whose *declarations* `cudarc` gates on a CUDA version, and the
//! loaded libraries' version numbers.
//!
//! `cudarc` declares a symbol only when its own build resolved a toolkit new enough, and its
//! dynamic loader **panics** when a symbol is missing. rstsr asks the loaded library instead: the
//! question the caller has is whether *this* machine can run an emulated product, and that is not
//! the build-time pin. The prototypes below are the ABI-stable headers'; compute types, math modes
//! and emulation strategies are passed as raw `u32`, because the Rust enums of the bindings may not
//! carry a variant that the loaded library knows.
//!
//! `dynamic-linking` links the symbols instead of probing them, so there the toolkit the crate was
//! built for decides; entries newer than the pin are then unavailable.

#![cfg_attr(rstsr_hip, allow(dead_code))]

use core::ffi::{c_int, c_void};
use cudarc::cublas::sys as cb;
use cudarc::cublaslt::sys as lt;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::OnceLock;

/// Compute types (`cublasComputeType_t`).
#[cfg(not(rstsr_hip))]
mod compute_values {
    pub(crate) const CUBLAS_COMPUTE_16F: u32 = 64;
    #[allow(dead_code)]
    pub(crate) const CUBLAS_COMPUTE_16F_PEDANTIC: u32 = 65;
    pub(crate) const CUBLAS_COMPUTE_32F: u32 = 68;
    pub(crate) const CUBLAS_COMPUTE_32F_PEDANTIC: u32 = 69;
    pub(crate) const CUBLAS_COMPUTE_64F: u32 = 70;
    pub(crate) const CUBLAS_COMPUTE_64F_PEDANTIC: u32 = 71;
    pub(crate) const CUBLAS_COMPUTE_32F_FAST_16F: u32 = 74;
    pub(crate) const CUBLAS_COMPUTE_32F_FAST_16BF: u32 = 75;
    pub(crate) const CUBLAS_COMPUTE_32F_FAST_TF32: u32 = 77;
    pub(crate) const CUBLAS_COMPUTE_32F_EMULATED_16BFX9: u32 = 78;
    pub(crate) const CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT: u32 = 79;
}

#[cfg(rstsr_hip)]
mod compute_values {
    use super::cb;
    pub(crate) const CUBLAS_COMPUTE_16F: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_16F as u32;
    #[allow(dead_code)]
    pub(crate) const CUBLAS_COMPUTE_16F_PEDANTIC: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_16F_PEDANTIC as u32;
    pub(crate) const CUBLAS_COMPUTE_32F: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_32F as u32;
    pub(crate) const CUBLAS_COMPUTE_32F_PEDANTIC: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC as u32;
    pub(crate) const CUBLAS_COMPUTE_64F: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_64F as u32;
    pub(crate) const CUBLAS_COMPUTE_64F_PEDANTIC: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_64F_PEDANTIC as u32;
    pub(crate) const CUBLAS_COMPUTE_32F_FAST_16F: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16F as u32;
    pub(crate) const CUBLAS_COMPUTE_32F_FAST_16BF: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF as u32;
    pub(crate) const CUBLAS_COMPUTE_32F_FAST_TF32: u32 = cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32 as u32;
    // hipBLAS has no emulation compute types; the HIP gates refuse before use.
    pub(crate) const CUBLAS_COMPUTE_32F_EMULATED_16BFX9: u32 = u32::MAX;
    pub(crate) const CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT: u32 = u32::MAX;
}

pub(crate) use compute_values::*;

#[cfg(not(rstsr_hip))]
mod math_values {
    #[allow(dead_code)]
    pub(crate) const CUBLAS_DEFAULT_MATH: u32 = 0;
    pub(crate) const CUBLAS_TENSOR_OP_MATH: u32 = 1;
    pub(crate) const CUBLAS_PEDANTIC_MATH: u32 = 2;
    pub(crate) const CUBLAS_TF32_TENSOR_OP_MATH: u32 = 3;
    pub(crate) const CUBLAS_FP32_EMULATED_BF16X9_MATH: u32 = 4;
    pub(crate) const CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH: u32 = 8;
}

#[cfg(rstsr_hip)]
mod math_values {
    use super::cb;
    #[allow(dead_code)]
    pub(crate) const CUBLAS_DEFAULT_MATH: u32 = cb::cublasMath_t::CUBLAS_DEFAULT_MATH as u32;
    pub(crate) const CUBLAS_TENSOR_OP_MATH: u32 = cb::cublasMath_t::CUBLAS_TENSOR_OP_MATH as u32;
    pub(crate) const CUBLAS_PEDANTIC_MATH: u32 = cb::cublasMath_t::CUBLAS_PEDANTIC_MATH as u32;
    pub(crate) const CUBLAS_TF32_TENSOR_OP_MATH: u32 = cb::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH as u32;
    // hipBLAS has no emulation math modes; the HIP gates refuse before use.
    pub(crate) const CUBLAS_FP32_EMULATED_BF16X9_MATH: u32 = u32::MAX;
    pub(crate) const CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH: u32 = u32::MAX;
}

pub(crate) use math_values::*;

/// Emulation strategies (`cublasEmulationStrategy_t`, `cudaEmulationStrategy_t`).
/// hipBLAS has no emulation strategy API; the HIP gates refuse before use.
#[cfg(not(rstsr_hip))]
#[allow(dead_code)]
pub(crate) const STRATEGY_DEFAULT: u32 = 0;
#[cfg(not(rstsr_hip))]
pub(crate) const STRATEGY_PERFORMANT: u32 = 1;
#[cfg(not(rstsr_hip))]
pub(crate) const STRATEGY_EAGER: u32 = 2;
#[cfg(rstsr_hip)]
#[allow(dead_code)]
pub(crate) const STRATEGY_DEFAULT: u32 = u32::MAX;
#[cfg(rstsr_hip)]
pub(crate) const STRATEGY_PERFORMANT: u32 = u32::MAX;
#[cfg(rstsr_hip)]
pub(crate) const STRATEGY_EAGER: u32 = u32::MAX;

/// Fixed-point mantissa control (`cudaEmulationMantissaControl_t`).
#[cfg(not(rstsr_hip))]
pub(crate) const MANTISSA_CONTROL_DYNAMIC: u32 = 0;
#[cfg(not(rstsr_hip))]
pub(crate) const MANTISSA_CONTROL_FIXED: u32 = 1;
#[cfg(rstsr_hip)]
pub(crate) const MANTISSA_CONTROL_DYNAMIC: u32 = u32::MAX;
#[cfg(rstsr_hip)]
pub(crate) const MANTISSA_CONTROL_FIXED: u32 = u32::MAX;

/// The classic GEMM algorithm choice (`cublasGemmAlgo_t`): the library picks.
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLAS_GEMM_DEFAULT: i32 = -1;
#[cfg(rstsr_hip)]
pub(crate) const CUBLAS_GEMM_DEFAULT: i32 = cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT as i32;

/// cuBLASLt matmul-descriptor attributes (`cublasLtMatmulDescAttributes_t`).
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_MATMUL_DESC_TRANSA: u32 = 3;
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_MATMUL_DESC_TRANSB: u32 = 4;
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR: u32 = 38;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_MATMUL_DESC_TRANSA: u32 =
    lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA as u32;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_MATMUL_DESC_TRANSB: u32 =
    lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB as u32;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR: u32 = u32::MAX;

/// cuBLASLt emulation-descriptor attributes (`cublasLtEmulationDescAttributes_t`).
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_EMULATION_DESC_STRATEGY: u32 = 0;
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL: u32 = 2;
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT: u32 = 3;
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER: u32 = 5;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_EMULATION_DESC_STRATEGY: u32 = u32::MAX;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL: u32 = u32::MAX;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT: u32 = u32::MAX;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER: u32 = u32::MAX;

/// cuBLASLt algorithm-capability attribute (`cublasLtMatmulAlgoCapAttributes_t`).
#[cfg(not(rstsr_hip))]
pub(crate) const CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT: u32 = 22;
#[cfg(rstsr_hip)]
pub(crate) const CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT: u32 = u32::MAX;

/// First cuBLAS version whose BF16x9 emulation the loaded library provides.
pub(crate) const CUBLAS_VERSION_BF16X9: i32 = 120_900;
/// First cuBLAS version whose fixed-point FP64 emulation the loaded library provides.
pub(crate) const CUBLAS_VERSION_FIXEDPOINT: i32 = 130_000;

pub(crate) type GetVersion = unsafe extern "C" fn(cb::cublasHandle_t, *mut c_int) -> cb::cublasStatus_t;
pub(crate) type SetWorkspace = unsafe extern "C" fn(cb::cublasHandle_t, *mut c_void, usize) -> cb::cublasStatus_t;
pub(crate) type SetStream = unsafe extern "C" fn(cb::cublasHandle_t, cb::cudaStream_t) -> cb::cublasStatus_t;
pub(crate) type GetMathMode = unsafe extern "C" fn(cb::cublasHandle_t, *mut u32) -> cb::cublasStatus_t;
pub(crate) type SetMathMode = unsafe extern "C" fn(cb::cublasHandle_t, u32) -> cb::cublasStatus_t;
pub(crate) type GetEmulationStrategy = unsafe extern "C" fn(cb::cublasHandle_t, *mut u32) -> cb::cublasStatus_t;
pub(crate) type SetEmulationStrategy = unsafe extern "C" fn(cb::cublasHandle_t, u32) -> cb::cublasStatus_t;
pub(crate) type GetMantissaControl = unsafe extern "C" fn(cb::cublasHandle_t, *mut u32) -> cb::cublasStatus_t;
pub(crate) type SetMantissaControl = unsafe extern "C" fn(cb::cublasHandle_t, u32) -> cb::cublasStatus_t;
pub(crate) type GetMantissaBits = unsafe extern "C" fn(cb::cublasHandle_t, *mut c_int) -> cb::cublasStatus_t;
pub(crate) type SetMantissaBits = unsafe extern "C" fn(cb::cublasHandle_t, c_int) -> cb::cublasStatus_t;
pub(crate) type GetMantissaPointer = unsafe extern "C" fn(cb::cublasHandle_t, *mut *mut c_int) -> cb::cublasStatus_t;
pub(crate) type SetMantissaPointer = unsafe extern "C" fn(cb::cublasHandle_t, *mut c_int) -> cb::cublasStatus_t;

/// `cublasGemmEx` with the raw compute type and algorithm choice.
#[allow(clippy::type_complexity)]
pub(crate) type GemmEx = unsafe extern "C" fn(
    cb::cublasHandle_t,
    cb::cublasOperation_t,
    cb::cublasOperation_t,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    cb::cudaDataType_t,
    c_int,
    *const c_void,
    cb::cudaDataType_t,
    c_int,
    *const c_void,
    *mut c_void,
    cb::cudaDataType_t,
    c_int,
    u32,
    i32,
) -> cb::cublasStatus_t;

/// `cublasGemmStridedBatchedEx` with the raw compute type and algorithm choice.
#[allow(clippy::type_complexity)]
pub(crate) type GemmStridedBatchedEx = unsafe extern "C" fn(
    cb::cublasHandle_t,
    cb::cublasOperation_t,
    cb::cublasOperation_t,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    cb::cudaDataType_t,
    c_int,
    i64,
    *const c_void,
    cb::cudaDataType_t,
    c_int,
    i64,
    *const c_void,
    *mut c_void,
    cb::cudaDataType_t,
    c_int,
    i64,
    c_int,
    u32,
    i32,
) -> cb::cublasStatus_t;

#[cfg(not(rstsr_hip))]
pub(crate) type LtGetVersion = unsafe extern "C" fn() -> usize;
#[cfg(rstsr_hip)]
pub(crate) type LtGetVersion = unsafe extern "C" fn(lt::cublasLtHandle_t, *mut c_int) -> lt::cublasStatus_t;
pub(crate) type LtMatmulDescCreate =
    unsafe extern "C" fn(*mut *mut c_void, u32, lt::cudaDataType_t) -> lt::cublasStatus_t;
pub(crate) type LtMatmulDescSetAttribute =
    unsafe extern "C" fn(*mut c_void, u32, *const c_void, usize) -> lt::cublasStatus_t;
pub(crate) type LtAlgoCapGetAttribute =
    unsafe extern "C" fn(*const c_void, u32, *mut c_void, usize, *mut usize) -> lt::cublasStatus_t;
pub(crate) type LtEmulationDescCreate = unsafe extern "C" fn(*mut *mut c_void) -> lt::cublasStatus_t;
pub(crate) type LtEmulationDescDestroy = unsafe extern "C" fn(*mut c_void) -> lt::cublasStatus_t;
pub(crate) type LtEmulationDescSetAttribute =
    unsafe extern "C" fn(*mut c_void, u32, *const c_void, usize) -> lt::cublasStatus_t;
#[allow(dead_code)]
pub(crate) type LtEmulationDescGetAttribute =
    unsafe extern "C" fn(*mut c_void, u32, *mut c_void, usize, *mut usize) -> lt::cublasStatus_t;

/// Which shared library an entry belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lib {
    Cublas,
    CublasLt,
}

#[cfg(not(rstsr_hip))]
const GET_VERSION: &[u8] = b"cublasGetVersion_v2\0";
#[cfg(rstsr_hip)]
const GET_VERSION: &[u8] = b"hipblasGetVersion\0";
#[cfg(not(rstsr_hip))]
const SET_WORKSPACE: &[u8] = b"cublasSetWorkspace_v2\0";
#[cfg(rstsr_hip)]
const SET_WORKSPACE: &[u8] = b"hipblasSetWorkspace\0";
#[cfg(not(rstsr_hip))]
const SET_STREAM: &[u8] = b"cublasSetStream_v2\0";
#[cfg(rstsr_hip)]
const SET_STREAM: &[u8] = b"hipblasSetStream\0";
#[cfg(not(rstsr_hip))]
const GET_MATH_MODE: &[u8] = b"cublasGetMathMode\0";
#[cfg(rstsr_hip)]
const GET_MATH_MODE: &[u8] = b"hipblasGetMathMode\0";
#[cfg(not(rstsr_hip))]
const SET_MATH_MODE: &[u8] = b"cublasSetMathMode\0";
#[cfg(rstsr_hip)]
const SET_MATH_MODE: &[u8] = b"hipblasSetMathMode\0";
#[cfg(not(rstsr_hip))]
const GET_EMULATION_STRATEGY: &[u8] = b"cublasGetEmulationStrategy\0";
#[cfg(rstsr_hip)]
const GET_EMULATION_STRATEGY: &[u8] = b"hipblasGetEmulationStrategy\0";
#[cfg(not(rstsr_hip))]
const SET_EMULATION_STRATEGY: &[u8] = b"cublasSetEmulationStrategy\0";
#[cfg(rstsr_hip)]
const SET_EMULATION_STRATEGY: &[u8] = b"hipblasSetEmulationStrategy\0";
#[cfg(not(rstsr_hip))]
const GET_MANTISSA_CONTROL: &[u8] = b"cublasGetFixedPointEmulationMantissaControl\0";
#[cfg(rstsr_hip)]
const GET_MANTISSA_CONTROL: &[u8] = b"hipblasGetFixedPointEmulationMantissaControl\0";
#[cfg(not(rstsr_hip))]
const SET_MANTISSA_CONTROL: &[u8] = b"cublasSetFixedPointEmulationMantissaControl\0";
#[cfg(rstsr_hip)]
const SET_MANTISSA_CONTROL: &[u8] = b"hipblasSetFixedPointEmulationMantissaControl\0";
#[cfg(not(rstsr_hip))]
const GET_MANTISSA_BITS: &[u8] = b"cublasGetFixedPointEmulationMaxMantissaBitCount\0";
#[cfg(rstsr_hip)]
const GET_MANTISSA_BITS: &[u8] = b"hipblasGetFixedPointEmulationMaxMantissaBitCount\0";
#[cfg(not(rstsr_hip))]
const SET_MANTISSA_BITS: &[u8] = b"cublasSetFixedPointEmulationMaxMantissaBitCount\0";
#[cfg(rstsr_hip)]
const SET_MANTISSA_BITS: &[u8] = b"hipblasSetFixedPointEmulationMaxMantissaBitCount\0";
#[cfg(not(rstsr_hip))]
const GET_MANTISSA_POINTER: &[u8] = b"cublasGetFixedPointEmulationMantissaBitCountPointer\0";
#[cfg(rstsr_hip)]
const GET_MANTISSA_POINTER: &[u8] = b"hipblasGetFixedPointEmulationMantissaBitCountPointer\0";
#[cfg(not(rstsr_hip))]
const SET_MANTISSA_POINTER: &[u8] = b"cublasSetFixedPointEmulationMantissaBitCountPointer\0";
#[cfg(rstsr_hip)]
const SET_MANTISSA_POINTER: &[u8] = b"hipblasSetFixedPointEmulationMantissaBitCountPointer\0";
#[cfg(not(rstsr_hip))]
const GEMM_EX: &[u8] = b"cublasGemmEx\0";
#[cfg(rstsr_hip)]
const GEMM_EX: &[u8] = b"hipblasGemmEx\0";
#[cfg(not(rstsr_hip))]
const GEMM_STRIDED_BATCHED_EX: &[u8] = b"cublasGemmStridedBatchedEx\0";
#[cfg(rstsr_hip)]
const GEMM_STRIDED_BATCHED_EX: &[u8] = b"hipblasGemmStridedBatchedEx\0";
#[cfg(not(rstsr_hip))]
const LT_GET_VERSION: &[u8] = b"cublasLtGetVersion\0";
#[cfg(rstsr_hip)]
const LT_GET_VERSION: &[u8] = b"hipblasLtGetVersion\0";
#[cfg(not(rstsr_hip))]
const LT_MATMUL_DESC_CREATE: &[u8] = b"cublasLtMatmulDescCreate\0";
#[cfg(rstsr_hip)]
const LT_MATMUL_DESC_CREATE: &[u8] = b"hipblasLtMatmulDescCreate\0";
#[cfg(not(rstsr_hip))]
const LT_MATMUL_DESC_SET_ATTRIBUTE: &[u8] = b"cublasLtMatmulDescSetAttribute\0";
#[cfg(rstsr_hip)]
const LT_MATMUL_DESC_SET_ATTRIBUTE: &[u8] = b"hipblasLtMatmulDescSetAttribute\0";
#[cfg(not(rstsr_hip))]
const LT_ALGO_CAP_GET_ATTRIBUTE: &[u8] = b"cublasLtMatmulAlgoCapGetAttribute\0";
#[cfg(rstsr_hip)]
const LT_ALGO_CAP_GET_ATTRIBUTE: &[u8] = b"hipblasLtMatmulAlgoCapGetAttribute\0";
#[cfg(not(rstsr_hip))]
const LT_EMULATION_DESC_CREATE: &[u8] = b"cublasLtEmulationDescCreate\0";
#[cfg(rstsr_hip)]
const LT_EMULATION_DESC_CREATE: &[u8] = b"hipblasLtEmulationDescCreate\0";
#[cfg(not(rstsr_hip))]
const LT_EMULATION_DESC_DESTROY: &[u8] = b"cublasLtEmulationDescDestroy\0";
#[cfg(rstsr_hip)]
const LT_EMULATION_DESC_DESTROY: &[u8] = b"hipblasLtEmulationDescDestroy\0";
#[cfg(not(rstsr_hip))]
const LT_EMULATION_DESC_SET_ATTRIBUTE: &[u8] = b"cublasLtEmulationDescSetAttribute\0";
#[cfg(rstsr_hip)]
const LT_EMULATION_DESC_SET_ATTRIBUTE: &[u8] = b"hipblasLtEmulationDescSetAttribute\0";
#[cfg(not(rstsr_hip))]
#[allow(dead_code)]
const LT_EMULATION_DESC_GET_ATTRIBUTE: &[u8] = b"cublasLtEmulationDescGetAttribute\0";
#[cfg(rstsr_hip)]
#[allow(dead_code)]
const LT_EMULATION_DESC_GET_ATTRIBUTE: &[u8] = b"hipblasLtEmulationDescGetAttribute\0";

/// One cached probe per symbol: `None` means the loaded library does not export it.
macro_rules! probed {
    ($name:ident, $ty:ident, $lib:ident, $symbol:ident) => {
        #[allow(dead_code)]
        pub(crate) fn $name() -> Option<$ty> {
            static CACHE: OnceLock<Option<$ty>> = OnceLock::new();
            *CACHE.get_or_init(|| lookup::<$ty>(Lib::$lib, $symbol))
        }
    };
}

probed!(get_version, GetVersion, Cublas, GET_VERSION);
probed!(set_workspace, SetWorkspace, Cublas, SET_WORKSPACE);
probed!(set_stream, SetStream, Cublas, SET_STREAM);
probed!(get_math_mode, GetMathMode, Cublas, GET_MATH_MODE);
probed!(set_math_mode, SetMathMode, Cublas, SET_MATH_MODE);
probed!(get_emulation_strategy, GetEmulationStrategy, Cublas, GET_EMULATION_STRATEGY);
probed!(set_emulation_strategy, SetEmulationStrategy, Cublas, SET_EMULATION_STRATEGY);
probed!(get_mantissa_control, GetMantissaControl, Cublas, GET_MANTISSA_CONTROL);
probed!(set_mantissa_control, SetMantissaControl, Cublas, SET_MANTISSA_CONTROL);
probed!(get_mantissa_bits, GetMantissaBits, Cublas, GET_MANTISSA_BITS);
probed!(set_mantissa_bits, SetMantissaBits, Cublas, SET_MANTISSA_BITS);
probed!(get_mantissa_pointer, GetMantissaPointer, Cublas, GET_MANTISSA_POINTER);
probed!(set_mantissa_pointer, SetMantissaPointer, Cublas, SET_MANTISSA_POINTER);
probed!(gemm_ex, GemmEx, Cublas, GEMM_EX);
probed!(gemm_strided_batched_ex, GemmStridedBatchedEx, Cublas, GEMM_STRIDED_BATCHED_EX);
probed!(lt_get_version, LtGetVersion, CublasLt, LT_GET_VERSION);
probed!(lt_matmul_desc_create, LtMatmulDescCreate, CublasLt, LT_MATMUL_DESC_CREATE);
probed!(lt_matmul_desc_set_attribute, LtMatmulDescSetAttribute, CublasLt, LT_MATMUL_DESC_SET_ATTRIBUTE);
probed!(lt_algo_cap_get_attribute, LtAlgoCapGetAttribute, CublasLt, LT_ALGO_CAP_GET_ATTRIBUTE);
probed!(lt_emulation_desc_create, LtEmulationDescCreate, CublasLt, LT_EMULATION_DESC_CREATE);
probed!(lt_emulation_desc_destroy, LtEmulationDescDestroy, CublasLt, LT_EMULATION_DESC_DESTROY);
probed!(lt_emulation_desc_set_attribute, LtEmulationDescSetAttribute, CublasLt, LT_EMULATION_DESC_SET_ATTRIBUTE);
probed!(lt_emulation_desc_get_attribute, LtEmulationDescGetAttribute, CublasLt, LT_EMULATION_DESC_GET_ATTRIBUTE);

/// Whether the loaded `libcublas` carries the handle math mode.
pub(crate) fn has_math_mode() -> bool {
    get_math_mode().is_some() && set_math_mode().is_some()
}

/// Whether the loaded `libcublas` carries the handle emulation strategy.
pub(crate) fn has_emulation_strategy() -> bool {
    get_emulation_strategy().is_some() && set_emulation_strategy().is_some()
}

/// Whether the loaded `libcublas` carries the fixed-point mantissa control and bit count.
pub(crate) fn has_fixedpoint_mantissa_control() -> bool {
    get_mantissa_control().is_some()
        && set_mantissa_control().is_some()
        && get_mantissa_bits().is_some()
        && set_mantissa_bits().is_some()
}

/// Whether the loaded `libcublas` carries the fixed-point mantissa readback pointer.
pub(crate) fn has_fixedpoint_mantissa_pointer() -> bool {
    get_mantissa_pointer().is_some() && set_mantissa_pointer().is_some()
}

/// Whether the loaded `libcublasLt` carries the emulation descriptor.
pub(crate) fn has_lt_emulation_desc() -> bool {
    lt_emulation_desc_create().is_some()
        && lt_emulation_desc_destroy().is_some()
        && lt_emulation_desc_set_attribute().is_some()
}

/// Whether the loaded `libcublasLt` carries the algorithm-capability query.
pub(crate) fn has_lt_algo_cap() -> bool {
    lt_algo_cap_get_attribute().is_some()
}

/// `cublasGetVersion_v2` of the loaded library, cached after its first success.
pub(crate) fn cublas_version(handle: cb::cublasHandle_t) -> Option<i32> {
    static CACHE: OnceLock<i32> = OnceLock::new();
    if let Some(&version) = CACHE.get() {
        return Some(version);
    }
    let get = get_version()?;
    let mut version = 0i32;
    // SAFETY: the handle is live, as its caller's use of it requires.
    let status = unsafe { get(handle, &mut version) };
    if status != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return None;
    }
    let _ = CACHE.set(version);
    Some(version)
}

/// `cublasLtGetVersion` of the loaded library, cached after its first success.
#[cfg(not(rstsr_hip))]
pub(crate) fn cublaslt_version() -> Option<usize> {
    static CACHE: OnceLock<usize> = OnceLock::new();
    if let Some(&version) = CACHE.get() {
        return Some(version);
    }
    let get = lt_get_version()?;
    // SAFETY: no arguments, and the symbol was probed.
    let version = unsafe { get() };
    if version == 0 {
        return None;
    }
    let _ = CACHE.set(version);
    Some(version)
}

/// hipBLASLt's version query needs a handle; a temporary handle is created once and cached.
#[cfg(rstsr_hip)]
pub(crate) fn cublaslt_version() -> Option<usize> {
    static CACHE: OnceLock<usize> = OnceLock::new();
    if let Some(&version) = CACHE.get() {
        return Some(version);
    }
    let get = lt_get_version()?;
    let mut handle = core::ptr::null_mut();
    // SAFETY: `handle` is a valid output slot; create/destroy are the library's own pair.
    if unsafe { lt::cublasLtCreate(&mut handle) } != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return None;
    }
    let mut version = 0 as c_int;
    // SAFETY: the handle is live and `version` is a valid output slot.
    let status = unsafe { get(handle, &mut version) };
    // SAFETY: the handle was created above and is not used after this destroy.
    unsafe { lt::cublasLtDestroy(handle) };
    if status != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS || version <= 0 {
        return None;
    }
    let _ = CACHE.set(version as usize);
    Some(version as usize)
}

/// Whether `version` reaches `threshold` (`None` never does).
pub(crate) fn at_least<T: PartialOrd>(version: Option<T>, threshold: T) -> bool {
    version.is_some_and(|v| v >= threshold)
}

#[cfg(not(feature = "dynamic-linking"))]
fn lookup<T: Copy>(lib: Lib, symbol: &'static [u8]) -> Option<T> {
    // SAFETY: `is_culib_present` only opens the library, and `get` resolves one symbol whose
    // signature `T` is.
    unsafe {
        let present = match lib {
            Lib::Cublas => cb::is_culib_present(),
            Lib::CublasLt => lt::is_culib_present(),
        };
        if !present {
            return None;
        }
        let table = match lib {
            Lib::Cublas => cb::culib(),
            Lib::CublasLt => lt::culib(),
        };
        table.get::<T>(symbol).ok().map(|resolved| *resolved)
    }
}

#[cfg(feature = "dynamic-linking")]
fn lookup<T: Copy>(lib: Lib, symbol: &'static [u8]) -> Option<T> {
    linked::address(lib, symbol).map(|address| {
        // SAFETY: the address is one of the declarations below, and `T` is that routine's
        // signature.
        unsafe { core::mem::transmute_copy::<*const c_void, T>(&address) }
    })
}

#[cfg(feature = "dynamic-linking")]
mod linked {
    use super::*;

    extern "C" {
        fn cublasGetVersion_v2(handle: cb::cublasHandle_t, version: *mut c_int) -> cb::cublasStatus_t;
        fn cublasSetWorkspace_v2(
            handle: cb::cublasHandle_t,
            workspace: *mut c_void,
            workspaceSizeInBytes: usize,
        ) -> cb::cublasStatus_t;
        fn cublasSetStream_v2(handle: cb::cublasHandle_t, stream: cb::cudaStream_t) -> cb::cublasStatus_t;
        fn cublasGetMathMode(handle: cb::cublasHandle_t, mode: *mut u32) -> cb::cublasStatus_t;
        fn cublasSetMathMode(handle: cb::cublasHandle_t, mode: u32) -> cb::cublasStatus_t;
        fn cublasGemmEx(
            handle: cb::cublasHandle_t,
            transa: cb::cublasOperation_t,
            transb: cb::cublasOperation_t,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: *const c_void,
            a: *const c_void,
            atype: cb::cudaDataType_t,
            lda: c_int,
            b: *const c_void,
            btype: cb::cudaDataType_t,
            ldb: c_int,
            beta: *const c_void,
            c: *mut c_void,
            ctype: cb::cudaDataType_t,
            ldc: c_int,
            compute_type: u32,
            algo: i32,
        ) -> cb::cublasStatus_t;
        fn cublasGemmStridedBatchedEx(
            handle: cb::cublasHandle_t,
            transa: cb::cublasOperation_t,
            transb: cb::cublasOperation_t,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: *const c_void,
            a: *const c_void,
            atype: cb::cudaDataType_t,
            lda: c_int,
            stride_a: i64,
            b: *const c_void,
            btype: cb::cudaDataType_t,
            ldb: c_int,
            stride_b: i64,
            beta: *const c_void,
            c: *mut c_void,
            ctype: cb::cudaDataType_t,
            ldc: c_int,
            stride_c: i64,
            batch: c_int,
            compute_type: u32,
            algo: i32,
        ) -> cb::cublasStatus_t;
        fn cublasLtGetVersion() -> usize;
        fn cublasLtMatmulDescCreate(
            matmul_desc: *mut *mut c_void,
            compute_type: u32,
            scale_type: lt::cudaDataType_t,
        ) -> lt::cublasStatus_t;
        fn cublasLtMatmulDescSetAttribute(
            matmul_desc: *mut c_void,
            attr: u32,
            buf: *const c_void,
            size_in_bytes: usize,
        ) -> lt::cublasStatus_t;
        fn cublasLtMatmulAlgoCapGetAttribute(
            algo: *const c_void,
            attr: u32,
            buf: *mut c_void,
            size_in_bytes: usize,
            size_written: *mut usize,
        ) -> lt::cublasStatus_t;
        #[cfg(cublas_math_mode)]
        fn cublasGetEmulationStrategy(handle: cb::cublasHandle_t, strategy: *mut u32) -> cb::cublasStatus_t;
        #[cfg(cublas_math_mode)]
        fn cublasSetEmulationStrategy(handle: cb::cublasHandle_t, strategy: u32) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasGetFixedPointEmulationMantissaControl(
            handle: cb::cublasHandle_t,
            control: *mut u32,
        ) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasSetFixedPointEmulationMantissaControl(handle: cb::cublasHandle_t, control: u32) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasGetFixedPointEmulationMaxMantissaBitCount(
            handle: cb::cublasHandle_t,
            bits: *mut c_int,
        ) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasSetFixedPointEmulationMaxMantissaBitCount(
            handle: cb::cublasHandle_t,
            bits: c_int,
        ) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasGetFixedPointEmulationMantissaBitCountPointer(
            handle: cb::cublasHandle_t,
            pointer: *mut *mut c_int,
        ) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasSetFixedPointEmulationMantissaBitCountPointer(
            handle: cb::cublasHandle_t,
            pointer: *mut c_int,
        ) -> cb::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasLtEmulationDescCreate(emulation_desc: *mut *mut c_void) -> lt::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasLtEmulationDescDestroy(emulation_desc: *mut c_void) -> lt::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasLtEmulationDescSetAttribute(
            emulation_desc: *mut c_void,
            attr: u32,
            buf: *const c_void,
            size_in_bytes: usize,
        ) -> lt::cublasStatus_t;
        #[cfg(cublas_fixedpoint_math)]
        fn cublasLtEmulationDescGetAttribute(
            emulation_desc: *mut c_void,
            attr: u32,
            buf: *mut c_void,
            size_in_bytes: usize,
            size_written: *mut usize,
        ) -> lt::cublasStatus_t;
    }

    /// The address of `symbol` in the build: `None` when the entry is not one this module
    /// declares (its toolkit pin is older than the routine).
    pub(super) fn address(lib: Lib, symbol: &'static [u8]) -> Option<*const c_void> {
        let address: *const c_void = match (lib, symbol) {
            (Lib::Cublas, GET_VERSION) => cublasGetVersion_v2 as *const c_void,
            (Lib::Cublas, SET_WORKSPACE) => cublasSetWorkspace_v2 as *const c_void,
            (Lib::Cublas, SET_STREAM) => cublasSetStream_v2 as *const c_void,
            (Lib::Cublas, GET_MATH_MODE) => cublasGetMathMode as *const c_void,
            (Lib::Cublas, SET_MATH_MODE) => cublasSetMathMode as *const c_void,
            (Lib::Cublas, GEMM_EX) => cublasGemmEx as *const c_void,
            (Lib::Cublas, GEMM_STRIDED_BATCHED_EX) => cublasGemmStridedBatchedEx as *const c_void,
            (Lib::CublasLt, LT_GET_VERSION) => cublasLtGetVersion as *const c_void,
            (Lib::CublasLt, LT_MATMUL_DESC_CREATE) => cublasLtMatmulDescCreate as *const c_void,
            (Lib::CublasLt, LT_MATMUL_DESC_SET_ATTRIBUTE) => cublasLtMatmulDescSetAttribute as *const c_void,
            (Lib::CublasLt, LT_ALGO_CAP_GET_ATTRIBUTE) => cublasLtMatmulAlgoCapGetAttribute as *const c_void,
            #[cfg(cublas_math_mode)]
            (Lib::Cublas, GET_EMULATION_STRATEGY) => cublasGetEmulationStrategy as *const c_void,
            #[cfg(cublas_math_mode)]
            (Lib::Cublas, SET_EMULATION_STRATEGY) => cublasSetEmulationStrategy as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::Cublas, GET_MANTISSA_CONTROL) => cublasGetFixedPointEmulationMantissaControl as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::Cublas, SET_MANTISSA_CONTROL) => cublasSetFixedPointEmulationMantissaControl as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::Cublas, GET_MANTISSA_BITS) => cublasGetFixedPointEmulationMaxMantissaBitCount as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::Cublas, SET_MANTISSA_BITS) => cublasSetFixedPointEmulationMaxMantissaBitCount as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::Cublas, GET_MANTISSA_POINTER) => cublasGetFixedPointEmulationMantissaBitCountPointer as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::Cublas, SET_MANTISSA_POINTER) => cublasSetFixedPointEmulationMantissaBitCountPointer as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::CublasLt, LT_EMULATION_DESC_CREATE) => cublasLtEmulationDescCreate as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::CublasLt, LT_EMULATION_DESC_DESTROY) => cublasLtEmulationDescDestroy as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::CublasLt, LT_EMULATION_DESC_SET_ATTRIBUTE) => cublasLtEmulationDescSetAttribute as *const c_void,
            #[cfg(cublas_fixedpoint_math)]
            (Lib::CublasLt, LT_EMULATION_DESC_GET_ATTRIBUTE) => cublasLtEmulationDescGetAttribute as *const c_void,
            _ => return None,
        };
        Some(address)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The compute types, math modes and strategies are pinned to the header numbers the drivers
    /// pass as raw `u32`; the bindings' enums may lack a variant under an older pin, so this pins
    /// the values rather than cross-checking them against those enums.
    #[test]
    fn compute_type_values_match_the_headers() {
        #[cfg(not(rstsr_hip))]
        {
            assert_eq!(CUBLAS_COMPUTE_16F, 64);
            assert_eq!(CUBLAS_COMPUTE_16F_PEDANTIC, 65);
            assert_eq!(CUBLAS_COMPUTE_32F, 68);
            assert_eq!(CUBLAS_COMPUTE_32F_PEDANTIC, 69);
            assert_eq!(CUBLAS_COMPUTE_64F, 70);
            assert_eq!(CUBLAS_COMPUTE_64F_PEDANTIC, 71);
            assert_eq!(CUBLAS_COMPUTE_32F_FAST_16F, 74);
            assert_eq!(CUBLAS_COMPUTE_32F_FAST_16BF, 75);
            assert_eq!(CUBLAS_COMPUTE_32F_FAST_TF32, 77);
            assert_eq!(CUBLAS_COMPUTE_32F_EMULATED_16BFX9, 78);
            assert_eq!(CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, 79);
            assert_eq!(CUBLAS_DEFAULT_MATH, 0);
            assert_eq!(CUBLAS_TENSOR_OP_MATH, 1);
            assert_eq!(CUBLAS_PEDANTIC_MATH, 2);
            assert_eq!(CUBLAS_TF32_TENSOR_OP_MATH, 3);
            assert_eq!(CUBLAS_FP32_EMULATED_BF16X9_MATH, 4);
            assert_eq!(CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 8);
            assert_eq!((STRATEGY_DEFAULT, STRATEGY_PERFORMANT, STRATEGY_EAGER), (0, 1, 2));
            assert_eq!((MANTISSA_CONTROL_DYNAMIC, MANTISSA_CONTROL_FIXED), (0, 1));
            assert_eq!(CUBLAS_GEMM_DEFAULT, -1);
        }
        #[cfg(rstsr_hip)]
        {
            assert_eq!(CUBLAS_COMPUTE_16F, 0);
            assert_eq!(CUBLAS_COMPUTE_16F_PEDANTIC, 1);
            assert_eq!(CUBLAS_COMPUTE_32F, 2);
            assert_eq!(CUBLAS_COMPUTE_32F_PEDANTIC, 3);
            assert_eq!(CUBLAS_COMPUTE_64F, 7);
            assert_eq!(CUBLAS_COMPUTE_64F_PEDANTIC, 8);
            assert_eq!(CUBLAS_COMPUTE_32F_FAST_16F, 4);
            assert_eq!(CUBLAS_COMPUTE_32F_FAST_16BF, 5);
            assert_eq!(CUBLAS_COMPUTE_32F_FAST_TF32, 6);
            assert_eq!(CUBLAS_COMPUTE_32F_EMULATED_16BFX9, u32::MAX);
            assert_eq!(CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, u32::MAX);
            assert_eq!(CUBLAS_DEFAULT_MATH, 0);
            assert_eq!(CUBLAS_TENSOR_OP_MATH, 5);
            assert_eq!(CUBLAS_PEDANTIC_MATH, 2);
            assert_eq!(CUBLAS_TF32_TENSOR_OP_MATH, 3);
            assert_eq!(CUBLAS_FP32_EMULATED_BF16X9_MATH, u32::MAX);
            assert_eq!(CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, u32::MAX);
            assert_eq!((STRATEGY_DEFAULT, STRATEGY_PERFORMANT, STRATEGY_EAGER), (u32::MAX, u32::MAX, u32::MAX));
            assert_eq!((MANTISSA_CONTROL_DYNAMIC, MANTISSA_CONTROL_FIXED), (u32::MAX, u32::MAX));
            assert_eq!(CUBLAS_GEMM_DEFAULT, 160);
        }
    }

    /// The descriptor and capability attributes are pinned to their header numbers, for the same
    /// reason as the compute types.
    #[test]
    fn descriptor_attribute_values_match_the_headers() {
        #[cfg(not(rstsr_hip))]
        {
            assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
            assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
            assert_eq!(CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, 38);
            assert_eq!(CUBLASLT_EMULATION_DESC_STRATEGY, 0);
            assert_eq!(CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, 2);
            assert_eq!(CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT, 3);
            assert_eq!(CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, 5);
            assert_eq!(CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT, 22);
        }
        #[cfg(rstsr_hip)]
        {
            assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 0);
            assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 1);
            assert_eq!(CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, u32::MAX);
            assert_eq!(CUBLASLT_EMULATION_DESC_STRATEGY, u32::MAX);
            assert_eq!(CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, u32::MAX);
            assert_eq!(CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT, u32::MAX);
            assert_eq!(CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, u32::MAX);
            assert_eq!(CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT, u32::MAX);
        }
    }

    /// The version thresholds are 12.9 (BF16x9) and 13.0 (fixed point), in the 3-digit
    /// `major*10000 + minor*100 + patch` spelling `cublasGetVersion_v2` reports.
    #[test]
    fn version_thresholds() {
        assert_eq!(CUBLAS_VERSION_BF16X9, 120_900);
        assert_eq!(CUBLAS_VERSION_FIXEDPOINT, 130_000);
        assert!(at_least(Some(120_900i32), CUBLAS_VERSION_BF16X9));
        assert!(!at_least(Some(120_800i32), CUBLAS_VERSION_BF16X9));
        assert!(at_least(Some(130_800i32), CUBLAS_VERSION_FIXEDPOINT));
        assert!(!at_least(Some(120_900i32), CUBLAS_VERSION_FIXEDPOINT));
        assert!(!at_least::<i32>(None, CUBLAS_VERSION_FIXEDPOINT));
    }

    /// A capability predicate is the conjunction of the entries it names; none of them may be
    /// assumed present.
    #[test]
    fn capability_predicates_are_probe_conjunctions() {
        assert_eq!(has_math_mode(), get_math_mode().is_some() && set_math_mode().is_some());
        assert_eq!(has_emulation_strategy(), get_emulation_strategy().is_some() && set_emulation_strategy().is_some());
        assert_eq!(
            has_fixedpoint_mantissa_control(),
            get_mantissa_control().is_some()
                && set_mantissa_control().is_some()
                && get_mantissa_bits().is_some()
                && set_mantissa_bits().is_some()
        );
        assert_eq!(
            has_fixedpoint_mantissa_pointer(),
            get_mantissa_pointer().is_some() && set_mantissa_pointer().is_some()
        );
        assert_eq!(
            has_lt_emulation_desc(),
            lt_emulation_desc_create().is_some()
                && lt_emulation_desc_destroy().is_some()
                && lt_emulation_desc_set_attribute().is_some()
        );
        assert_eq!(has_lt_algo_cap(), lt_algo_cap_get_attribute().is_some());
    }

    /// The probes are stable: a symbol either resolves on every call or on none.
    #[test]
    fn probes_are_cached() {
        assert_eq!(get_version().is_some(), get_version().is_some());
        assert_eq!(set_workspace().is_some(), set_workspace().is_some());
        assert_eq!(set_stream().is_some(), set_stream().is_some());
        assert_eq!(gemm_ex().is_some(), gemm_ex().is_some());
        assert_eq!(lt_get_version().is_some(), lt_get_version().is_some());
    }
}
