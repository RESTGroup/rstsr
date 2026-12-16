//! The rstsr-hip build script: the HIP twin of `rstsr-cuda`'s.
//!
//! The shared sources select their HIP arms with the crate-private
//! `cfg(rstsr_hip)`, which this script enables unconditionally. The remaining
//! cfgs mirror the facts `rstsr-cuda` resolves from its CUDA toolkit pin:
//!
//! - hipBLAS exports `hipblasGetMathMode`/`hipblasSetMathMode` and the `HIPBLAS_PEDANTIC_MATH`
//!   mode, so `cublas_math_mode` is on;
//! - hipBLAS has no fixed-point FP64 emulation (`cublas_fixedpoint_math` off);
//! - hipSOLVER lacks the generic indefinite/Xsygvd entries and the CUDA 13 emulation controls
//!   (`cusolver_x_symbols`, `cusolver_xsygvd`, `cusolver_emulation_math`,
//!   `cusolver_fixedpoint_mantissa` off);
//! - hipTensor serves the cuTENSOR-shaped API only when the optional `hiptensor` feature is on
//!   (`cutensor_bindings`);
//! - in the default fallback-loading mode the tensor libraries are dlopened
//!   (`cutensor_dynamic_loading`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(rstsr_hip)");
    println!("cargo:rustc-cfg=rstsr_hip");
    println!("cargo:rustc-check-cfg=cfg(cublas_math_mode)");
    println!("cargo:rustc-check-cfg=cfg(cublas_fixedpoint_math)");
    println!("cargo:rustc-check-cfg=cfg(cutensor_bindings)");
    println!("cargo:rustc-check-cfg=cfg(cutensor_dynamic_loading)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_x_symbols)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_xsygvd)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_xgeev)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_emulation_math)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_fixedpoint_mantissa)");

    // hipBLAS has the handle math mode and the pedantic mode; no emulation.
    println!("cargo:rustc-cfg=cublas_math_mode");
    // hipTensor bindings follow the optional feature.
    if std::env::var_os("CARGO_FEATURE_HIPTENSOR").is_some() {
        println!("cargo:rustc-cfg=cutensor_bindings");
    }
    // the default load mode is fallback dynamic loading.
    if std::env::var_os("CARGO_FEATURE_DYNAMIC_LINKING").is_none() {
        println!("cargo:rustc-cfg=cutensor_dynamic_loading");
    }
}
