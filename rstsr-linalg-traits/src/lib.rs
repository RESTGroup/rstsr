//! Dispatch families of the RSTSR linear-algebra API.
//!
//! Every operation is one *dispatch family* generated in [`traits_def`]: a
//! dispatch trait (`EighAPI`), the panic-version free function that anchors the
//! family (`eigh`), and its fallible variant (`eigh_f`). Device crates implement
//! the traits; callers reach the free functions through the `rstsr` facade as
//! `rt::linalg::<name>`.
//!
//! [`prelude`] is the user-facing export surface. [`prelude_dev`],
//! [`ref_impl_blas`] and [`stack`] are developer-facing, and the optional
//! `faer` feature adds the `faer_impl` module with the `DeviceFaer`
//! implementations.

#![allow(clippy::type_complexity)]
#![allow(non_camel_case_types)]

pub mod prelude;
pub mod prelude_dev;
pub mod ref_impl_blas;
pub mod stack;
pub mod traits_def;

#[cfg(feature = "faer")]
pub mod faer_impl;
