//! Whether a routine may call its generic (`cusolverDnX<routine>`) entry.
//!
//! The generic entries carry a CUDA toolkit floor (`Xsytrf` and `Xhetrf` 13.4,
//! `Xsygvd` 13.2, ...). Two facts decide whether one is reachable:
//!
//! - the toolkit cudarc was built for (`cudarc::driver::sys::CUDA_VERSION`, a constant: cudarc
//!   resolves it from `CUDARC_CUDA_VERSION`, an explicit version feature or the build system, and
//!   exactly one arm survives);
//! - the library this process actually loaded. cudarc's cuSOLVER bindings declare *every* entry
//!   whatever the version and resolve each symbol on its first call, so a binary built for an older
//!   toolkit can still call a newer entry, and one built for a newer toolkit must not call an entry
//!   its runtime lacks.
//!
//! The default (`RSTSR_CUDA_GATE` unset) therefore asks the loaded library, not
//! the build version: that is the question the caller has. The build version is
//! the answer only under `dynamic-linking`, where the loader resolves the
//! symbols and no probe exists.

use core::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// The CUDA toolkit the cuSOLVER bindings were built for: the ceiling only
/// when the loader resolves the symbols (`dynamic-linking`), since a
/// dynamically loaded library is asked for the symbol itself.
#[cfg(feature = "dynamic-linking")]
pub(crate) const BUILD_VERSION: u32 = cudarc::driver::sys::CUDA_VERSION;

/// The route `RSTSR_CUDA_GATE` forces. `Auto` asks the loaded library; the
/// other two pin one arm so a test (or a caller who wants the conservative
/// route) can run the arm the toolkit does not select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gate {
    Auto,
    Generic,
    Legacy,
}

/// `None`, or anything unrecognized, is [`Gate::Auto`].
pub(crate) fn parse_gate(value: Option<&str>) -> Gate {
    match value.map(str::trim) {
        Some(value) if value.eq_ignore_ascii_case("x") || value.eq_ignore_ascii_case("generic") => Gate::Generic,
        Some(value) if value.eq_ignore_ascii_case("legacy") => Gate::Legacy,
        _ => Gate::Auto,
    }
}

#[cfg(test)]
thread_local! {
    /// The arm a test pinned (see [`forced_gate`]).
    static FORCED_GATE: std::cell::Cell<Option<Gate>> = const { std::cell::Cell::new(None) };
}

/// The forced route, read once per process.
fn gate() -> Gate {
    #[cfg(test)]
    if let Some(forced) = FORCED_GATE.with(std::cell::Cell::get) {
        return forced;
    }
    static GATE: OnceLock<Gate> = OnceLock::new();
    *GATE.get_or_init(|| parse_gate(std::env::var("RSTSR_CUDA_GATE").ok().as_deref()))
}

/// Pin the route for this thread until the returned guard drops: the device
/// suite runs single-threaded, so a test can exercise the arm the loaded
/// library does not select.
#[cfg(test)]
pub(crate) fn forced_gate(gate: Gate) -> impl Drop {
    struct Restore(Option<Gate>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED_GATE.with(|forced| forced.set(self.0));
        }
    }
    let previous = FORCED_GATE.with(|forced| forced.replace(Some(gate)));
    Restore(previous)
}

/// Whether the generic entry `symbol` — added in CUDA `min` — can be called by
/// this process.
pub(crate) fn generic_entry_available(min: u32, symbol: &'static [u8]) -> bool {
    available_with(gate(), min, symbol)
}

fn available_with(gate: Gate, min: u32, symbol: &'static [u8]) -> bool {
    match gate {
        Gate::Generic => true,
        Gate::Legacy => false,
        Gate::Auto => probed(min, symbol),
    }
}

/// The probe answers for the loaded library; each symbol is resolved once.
#[cfg(not(feature = "dynamic-linking"))]
fn probed(_min: u32, symbol: &'static [u8]) -> bool {
    /// One resolved symbol and whether the loaded library exports it.
    type Probe = (&'static [u8], bool);
    static PROBES: OnceLock<Mutex<Vec<Probe>>> = OnceLock::new();
    let probes = PROBES.get_or_init(|| Mutex::new(Vec::new()));
    let mut probes = probes.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, available)) = probes.iter().find(|(name, _)| *name == symbol) {
        return *available;
    }
    // SAFETY: `is_culib_present` only opens the library handle and `get` only
    // resolves one symbol; neither calls into the library
    let available = unsafe {
        cudarc::cusolver::sys::is_culib_present() && cudarc::cusolver::sys::culib().get::<*mut c_void>(symbol).is_ok()
    };
    probes.push((symbol, available));
    available
}

/// Under `dynamic-linking` the loader resolves the symbols, so the toolkit the
/// bindings were built for is the ceiling.
#[cfg(feature = "dynamic-linking")]
fn probed(min: u32, _symbol: &'static [u8]) -> bool {
    min <= BUILD_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_override_reads_its_values() {
        assert_eq!(parse_gate(None), Gate::Auto);
        assert_eq!(parse_gate(Some("")), Gate::Auto);
        assert_eq!(parse_gate(Some(" auto ")), Gate::Auto);
        assert_eq!(parse_gate(Some("x")), Gate::Generic);
        assert_eq!(parse_gate(Some("GENERIC")), Gate::Generic);
        assert_eq!(parse_gate(Some("legacy")), Gate::Legacy);
        assert_eq!(parse_gate(Some("nonsense")), Gate::Auto);
    }

    #[test]
    fn the_pin_forces_the_arm_and_restores() {
        assert_eq!(gate(), Gate::Auto);
        {
            let _pin = forced_gate(Gate::Legacy);
            assert_eq!(gate(), Gate::Legacy);
            assert!(!generic_entry_available(11_040, b"cusolverDnXpotrf\0"));
        }
        assert_eq!(gate(), Gate::Auto);
    }

    #[test]
    fn the_override_pins_one_arm() {
        assert!(available_with(Gate::Generic, u32::MAX, b"cusolverDnXno_such_entry\0"));
        assert!(!available_with(Gate::Legacy, 11_040, b"cusolverDnXpotrf\0"));
    }

    #[test]
    fn the_probe_answers_for_the_loaded_library() {
        assert!(!available_with(Gate::Auto, 11_040, b"cusolverDnXno_such_entry\0"));
        // an entry present in every supported toolkit, when there is a library
        // to ask (the host-only test runs have none)
        if unsafe { cudarc::cusolver::sys::is_culib_present() } {
            assert!(available_with(Gate::Auto, 11_040, b"cusolverDnXpotrf\0"));
        }
    }

    #[cfg(feature = "dynamic-linking")]
    #[test]
    fn the_build_version_is_a_toolkit_cudarc_knows() {
        assert!(BUILD_VERSION >= 11_040, "{BUILD_VERSION}");
        assert_eq!(BUILD_VERSION % 10, 0, "{BUILD_VERSION}");
    }
}
