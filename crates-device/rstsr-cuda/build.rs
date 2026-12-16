//! Tells the crate which cuBLAS bindings `cudarc` was built with.
//!
//! `cudarc` gates part of its `cublas` bindings on the CUDA version it is built for (the
//! `CUDARC_CUDA_VERSION` environment variable, else an explicit `cuda-XXXXX` feature, else
//! `nvcc --version` under `cuda-version-from-build-system`): `cublasSetMathMode` from 12.9 on,
//! the fixed-point FP64 emulation math mode from 13.0 on. A dependency's features are not visible
//! to `cfg`, so the version is resolved here the same way `cudarc` resolves it, and turned into:
//!
//! - `cublas_math_mode`: the handle math-mode entries are bound;
//! - `cublas_fixedpoint_math`: `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` is bound.
//!
//! The default build probes the loaded library instead of linking it (see
//! `cublas_wrap::symbols`), so these cfgs gate only that module's `dynamic-linking` declarations
//! and the tests' expectations.
//!
//! This script sees this crate's features, not `cudarc`'s: a `cudarc` version feature enabled by
//! another crate directly is invisible here. In that case set `CUDARC_CUDA_VERSION` to the version
//! that feature names.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDARC_CUDA_VERSION");
    // the shared sources cfg their HIP twin on `rstsr_hip`, which only
    // the sibling rstsr-hip crate enables; this crate never sets it
    println!("cargo:rustc-check-cfg=cfg(rstsr_hip)");
    println!("cargo:rustc-check-cfg=cfg(cublas_math_mode)");
    println!("cargo:rustc-check-cfg=cfg(cublas_fixedpoint_math)");
    println!("cargo:rustc-check-cfg=cfg(cutensor_bindings)");
    println!("cargo:rustc-check-cfg=cfg(cutensor_dynamic_loading)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_x_symbols)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_xsygvd)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_xgeev)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_emulation_math)");
    println!("cargo:rustc-check-cfg=cfg(cusolver_fixedpoint_mantissa)");

    let (major, minor) = cudarc_cuda_version().unwrap_or((0, 0));
    if (major, minor) >= (12, 9) {
        println!("cargo:rustc-cfg=cublas_math_mode");
    }
    if (major, minor) >= (13, 0) {
        println!("cargo:rustc-cfg=cublas_fixedpoint_math");
    }
    // `cusolverDnGet/SetMathMode` and `cusolverDnGet/SetEmulationStrategy` are new in cuSOLVER 13.0
    // (cudarc declares them from `cuda-13000` on)
    if (major, minor) >= (13, 0) {
        println!("cargo:rustc-cfg=cusolver_emulation_math");
    }
    // `cusolverDnGet/SetFixedPointEmulationMantissaControl` and `MaxMantissaBitCount` from 13.2 on
    if (major, minor) >= (13, 2) {
        println!("cargo:rustc-cfg=cusolver_fixedpoint_mantissa");
    }
    // the cuSOLVER generic indefinite entries (Xsytrf/Xhetrf/Xhetrs) are 13.4+
    if (major, minor) >= (13, 4) {
        println!("cargo:rustc-cfg=cusolver_x_symbols");
    }
    // the cuSOLVER generic eigensolver (Xsygvd) is 13.2+
    if (major, minor) >= (13, 2) {
        println!("cargo:rustc-cfg=cusolver_xsygvd");
    }
    // Xgeev arrived in CUDA 12.6 Update 2 (cuSOLVER 11.7), not in 12.6 GA.
    // cudarc has no pin between 12.6 and 12.8, so the linked declarations require
    // 12.8+; the default build probes the loaded library instead.
    if xgeev_linked(Some((major, minor))) {
        println!("cargo:rustc-cfg=cusolver_xgeev");
    }
    if cutensor_bindings(Some((major, minor))) {
        println!("cargo:rustc-cfg=cutensor_bindings");
        // Under `dynamic-linking` cudarc links `-lcutensor` and drops `culib()`, so the compute
        // descriptor globals must come from `extern` statics instead of `libloading` lookups.
        if std::env::var_os("CARGO_FEATURE_DYNAMIC_LINKING").is_none() {
            println!("cargo:rustc-cfg=cutensor_dynamic_loading");
        }
    }
}

/// Whether cudarc compiles its `cutensor` module for this resolved CUDA version: every supported
/// pin from 12.0 up (cudarc compiles the module out for the 11.4-11.8 pins).
fn cutensor_bindings(version: Option<(u32, u32)>) -> bool {
    version.is_some_and(|(major, _)| major >= 12)
}

/// Whether the `cusolver_xgeev` cfg may declare and link `cusolverDnXgeev`: the
/// generic non-symmetric eigensolver arrived in CUDA 12.6 Update 2 (cuSOLVER
/// 11.7), which cudarc cannot pin; 12.8 is the first pin that guarantees it.
fn xgeev_linked(version: Option<(u32, u32)>) -> bool {
    version.is_some_and(|(major, minor)| (major, minor) >= (12, 8))
}

/// `(major, minor)` of the CUDA version `cudarc` binds, or `None` when it cannot be told (nvcc
/// absent: `cudarc`'s own build script then fails unless it pins a version feature).
fn cudarc_cuda_version() -> Option<(u32, u32)> {
    if let Ok(v) = std::env::var("CUDARC_CUDA_VERSION") {
        // cudarc spells a version `format!("{major}0{minor}0")` and matches the whole value
        // against that pattern (`12060` is 12.6, `13000` is 13.0), panicking on anything else in
        // its own build script; so this parse sees every value that builds.
        if let Some((major, minor)) = parse_cudarc_version(&v) {
            return Some((major, minor));
        }
        // an unparsable value is cudarc's build script's error to report
        return None;
    }
    // cudarc's own precedence: the highest explicit version feature wins. Cargo unifies this
    // crate's features, so a pin selected by a dependent through `rstsr-cuda/cuda-XXXXX` is seen
    // here too.
    if let Some(version) = cuda_version_from_features() {
        return Some(version);
    }
    // docs.rs has no toolkit; the `docs` feature also pins `cuda-12060`, so this is normally
    // unreachable, but keep the fallback for a docs build with the version feature stripped.
    if std::env::var_os("CARGO_FEATURE_DOCS").is_some() {
        return Some((12, 6));
    }
    let Ok(output) = Command::new("nvcc").arg("--version").output() else {
        return None;
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    // line 4: `Cuda compilation tools, release 13.2, V13.2.78`
    let release = stdout.lines().nth(3).and_then(|l| l.split(", ").nth(1))?;
    let number = release.strip_prefix("release ")?;
    let (major, minor) = number.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// The CUDA version whose `cuda-XXXXX` feature is enabled, if any.
///
/// Cargo exposes every enabled feature as `CARGO_FEATURE_<NAME>`, and a cudarc pin is spelled
/// `cuda-{major}0{minor}0`, so any pin cudarc supports resolves here without a list to extend: a
/// newer toolkit does not silently disable the crate's cfgs.
fn cuda_version_from_features() -> Option<(u32, u32)> {
    let (version, unknown) = highest_pin(std::env::vars().map(|(name, _)| name));
    for name in unknown {
        println!("cargo:warning=rstsr-cuda: ignoring the CUDA pin feature `{name}`: unrecognized version spelling");
    }
    version
}

/// The highest cudarc pin among the enabled feature names, and the pin names whose spelling this
/// build script cannot read. A `cuda-*` feature that is not numeric is not a pin.
fn highest_pin(names: impl Iterator<Item = String>) -> (Option<(u32, u32)>, Vec<String>) {
    let mut best: Option<(u32, u32)> = None;
    let mut unknown = Vec::new();
    for name in names {
        let Some(digits) = name.strip_prefix("CARGO_FEATURE_CUDA_") else { continue };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        match parse_cudarc_version(digits) {
            Some(version) => match best {
                Some(current) if current >= version => {},
                _ => best = Some(version),
            },
            None => unknown.push(name),
        }
    }
    (best, unknown)
}

/// Parse the `{major}0{minor}0` spelling `cudarc` matches `CUDARC_CUDA_VERSION` against: `12060`
/// is (12, 6), `13000` is (13, 0). The zeros are literal separators, and `cudarc` 0.19's supported
/// majors are two-digit and its minors one-digit, which pins the lengths here.
fn parse_cudarc_version(v: &str) -> Option<(u32, u32)> {
    let rest = v.strip_suffix('0')?;
    let (major, minor) = rest.split_once('0')?;
    if major.len() != 2 || minor.len() != 1 {
        return None;
    }
    Some((major.parse().ok()?, minor.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::parse_cudarc_version as parse;

    /// The spellings `cudarc`'s supported versions produce all parse to their version.
    #[test]
    fn cudarc_spelling_parses() {
        assert_eq!(parse("12060"), Some((12, 6)));
        assert_eq!(parse("12090"), Some((12, 9)));
        assert_eq!(parse("13000"), Some((13, 0)));
        assert_eq!(parse("13040"), Some((13, 4)));
        assert_eq!(parse("11080"), Some((11, 8)));
        assert_eq!(parse("12000"), Some((12, 0)));
    }

    /// Anything `cudarc` would panic on stays `None` here, including the six-character spelling
    /// this file once assumed.
    #[test]
    fn other_spellings_are_refused() {
        assert_eq!(parse("120600"), None);
        assert_eq!(parse("1206"), None);
        assert_eq!(parse("13.0"), None);
        assert_eq!(parse("1206x"), None);
        assert_eq!(parse(""), None);
    }

    /// The `cutensor_bindings` cfg follows the cudarc pin: on from 12.0, off for the 11.x pins
    /// cudarc compiles its `cutensor` module out for, and off when the version is unresolvable.
    #[test]
    fn cutensor_bindings_track_the_cudarc_pin() {
        assert!(super::cutensor_bindings(Some((13, 2))));
        assert!(super::cutensor_bindings(Some((12, 0))));
        assert!(!super::cutensor_bindings(Some((11, 8))));
        assert!(!super::cutensor_bindings(Some((11, 4))));
        assert!(!super::cutensor_bindings(Some((0, 0))));
        assert!(!super::cutensor_bindings(None));
    }

    /// The linked `Xgeev` declarations need the first cudarc pin that guarantees the symbols
    /// (12.8); 12.6 GA predates them and the default build probes at run time instead.
    #[test]
    fn xgeev_linked_requires_the_cuda_12_8_pin() {
        assert!(!super::xgeev_linked(Some((12, 6))));
        assert!(!super::xgeev_linked(Some((10, 0))));
        assert!(!super::xgeev_linked(None));
        assert!(super::xgeev_linked(Some((12, 8))));
        assert!(super::xgeev_linked(Some((12, 9))));
        assert!(super::xgeev_linked(Some((13, 0))));
    }

    /// Any pin cudarc supports resolves without a list to extend; the highest enabled pin wins, and
    /// a spelling this build script cannot read is reported instead of silently ignored.
    #[test]
    fn pins_resolve_without_a_list() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(super::highest_pin(names(&["CARGO_FEATURE_CUDA_13040"]).into_iter()).0, Some((13, 4)));
        // pins this crate has never heard of
        assert_eq!(super::highest_pin(names(&["CARGO_FEATURE_CUDA_13050"]).into_iter()).0, Some((13, 5)));
        assert_eq!(super::highest_pin(names(&["CARGO_FEATURE_CUDA_14000"]).into_iter()).0, Some((14, 0)));
        // the highest of several enabled pins
        assert_eq!(
            super::highest_pin(names(&["CARGO_FEATURE_CUDA_12060", "CARGO_FEATURE_CUDA_13020"]).into_iter()).0,
            Some((13, 2))
        );
        // a non-pin feature is not a version
        assert_eq!(
            super::highest_pin(
                names(&["CARGO_FEATURE_CUDA_VERSION_FROM_BUILD_SYSTEM", "CARGO_FEATURE_DOCS"]).into_iter()
            ),
            (None, Vec::new())
        );
        // an unreadable pin spelling is reported, never silently dropped
        let (version, unknown) = super::highest_pin(names(&["CARGO_FEATURE_CUDA_13100"]).into_iter());
        assert_eq!(version, None);
        assert_eq!(unknown, vec!["CARGO_FEATURE_CUDA_13100".to_string()]);
    }
}
