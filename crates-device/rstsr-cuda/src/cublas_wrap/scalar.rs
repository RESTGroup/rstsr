//! The type facts every cuBLAS entry needs for a scalar: the FFI atom type.

use crate::dtype::CudaDType;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use num::Complex;

/// The scalars the typed cuBLAS entries cover: the real and complex floats.
/// Public as the supertrait of the public routine traits; the rest of the
/// layer is `pub(crate)`.
pub trait CublasScalar: CudaDType {
    /// The FFI atom type this scalar is passed as: itself, or cudarc's
    /// complex type of the same size (pointer casts only).
    type Atom;
}

impl CublasScalar for f32 {
    type Atom = f32;
}

impl CublasScalar for f64 {
    type Atom = f64;
}

impl CublasScalar for Complex<f32> {
    type Atom = cudarc::cublas::sys::cuFloatComplex;
}

impl CublasScalar for Complex<f64> {
    type Atom = cudarc::cublas::sys::cuDoubleComplex;
}
