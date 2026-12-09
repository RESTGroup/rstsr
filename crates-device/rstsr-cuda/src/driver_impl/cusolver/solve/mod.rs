// `x<routine>` calls the generic (cusolverDnX) entry; `<routine>` calls the
// legacy typed one and, when the generic entry is version-gated, carries both
// routes with the dispatch that picks between them.
pub mod gesv;
pub mod getri;
pub mod sysv;
pub mod sytrf;
pub mod xgetrf;
pub mod xgetrs;
pub mod xhetrf;
pub mod xhetrs;
pub mod xpotrf;
pub mod xsytrf;
pub mod xsytrs;
