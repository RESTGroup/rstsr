//! Which route a routine takes where the loaded library and the build
//! disagree.
//!
//! The route of a version-gated routine is decided by the *loaded* library, not
//! by the build: cudarc's bindings are version-independent at the C level, and a
//! binary built for an older toolkit can call a newer entry (measured — see
//! [`crate::cusolver_wrap::x_symbol`]). This module holds the one policy knob:
//! `RSTSR_CUDA_GATE` pins an arm for a test or a caller who wants the
//! conservative route, and the probe is the default.

#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::OnceLock;

/// The route `RSTSR_CUDA_GATE` forces. `Auto` asks the loaded library; the
/// other two pin one arm so a test (or a caller who wants the conservative
/// route) can run the arm the toolkit does not select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gate {
    Auto,
    Generic,
    Legacy,
}

/// `None` is [`Gate::Auto`]; an unrecognized value warns once and takes
/// `Auto` too, so a typo does not silently mean the same thing as unset.
pub(crate) fn parse_gate(value: Option<&str>) -> Gate {
    match value.map(str::trim) {
        None => Gate::Auto,
        Some(value) if value.is_empty() || value.eq_ignore_ascii_case("auto") => Gate::Auto,
        Some(value) if value.eq_ignore_ascii_case("x") || value.eq_ignore_ascii_case("generic") => Gate::Generic,
        Some(value) if value.eq_ignore_ascii_case("legacy") => Gate::Legacy,
        Some(value) => {
            eprintln!(
                "rstsr-{}: unknown {}={value:?}; using auto",
                crate::backend::BACKEND_LOWER,
                crate::backend::env_name("GATE")
            );
            Gate::Auto
        },
    }
}

#[cfg(test)]
thread_local! {
    /// The arm a test pinned (see [`forced_gate`]).
    static FORCED_GATE: std::cell::Cell<Option<Gate>> = const { std::cell::Cell::new(None) };
}

/// The forced route, read once per process.
pub(crate) fn gate() -> Gate {
    #[cfg(test)]
    if let Some(forced) = FORCED_GATE.with(std::cell::Cell::get) {
        return forced;
    }
    static GATE: OnceLock<Gate> = OnceLock::new();
    *GATE.get_or_init(|| parse_gate(std::env::var(crate::backend::env_name("GATE")).ok().as_deref()))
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
        let auto = gate();
        {
            let _pin = forced_gate(Gate::Legacy);
            assert_eq!(gate(), Gate::Legacy);
        }
        assert_eq!(gate(), auto);
    }
}
