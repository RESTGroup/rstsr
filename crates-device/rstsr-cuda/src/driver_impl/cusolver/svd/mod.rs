//! The cuSOLVER SVD translations: `gesvd` (the generic `Xgesvd` entry);
//! `gesdd` is declared absent (cuSOLVER has no divide-and-conquer SVD).

pub mod xgesvd;
