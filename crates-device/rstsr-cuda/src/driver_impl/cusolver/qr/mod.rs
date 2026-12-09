//! The QR family's translations: `xgeqrf` calls the generic
//! (`cusolverDnXgeqrf`) entry, `orgqr` the legacy typed one.

pub mod orgqr;
pub mod xgeqrf;
