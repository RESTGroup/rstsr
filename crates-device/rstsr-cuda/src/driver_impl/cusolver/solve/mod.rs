// `x<routine>` calls the generic (cusolverDnX) entry; `<routine>` calls the
// legacy typed one and, when the generic entry is version-gated, carries both
// routes with the dispatch that picks between them.
pub mod sysv;
pub mod sytrf;
pub mod xpotrf;
pub mod xsytrs;
