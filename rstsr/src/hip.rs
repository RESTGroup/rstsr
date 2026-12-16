//! Alias of [`rstsr_hip::prelude`] — the HIP device backend (`rstsr-hip`),
//! wired by the cargo feature `hip`.
//!
//! Glob [`prelude`] for the device types and traits; the free functions live in
//! [`prelude::rstsr_funcs`], also reachable as `rt::hip::*` through the facade
//! prelude's `rt` module.
//!
//! The hipTensor wrapper is reachable as [`cutensor_wrap`] under the
//! `hiptensor` feature.

pub use rstsr_hip::prelude;

/// The canonical HIP device spelling (the shared tree spells the struct
/// `DeviceCuda`; both spellings are the same zero-cost type).
pub use rstsr_hip::DeviceHip;

#[cfg(feature = "hiptensor")]
pub use rstsr_hip::cutensor_wrap;
