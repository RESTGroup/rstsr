//! The type facts every cuSOLVER entry needs for a scalar: the FFI atom type.

use crate::dtype::CudaDType;
use num::Complex;

/// The scalars the typed cuSOLVER entries cover: the real and complex floats.
pub trait CusolverScalar: CudaDType {
    /// The FFI atom type this scalar is passed as: itself, or cudarc's
    /// complex type of the same size (pointer casts only). cudarc declares
    /// that pair once per library, so it is another type than cuBLAS's.
    type Atom;
}

impl CusolverScalar for f32 {
    type Atom = f32;
}

impl CusolverScalar for f64 {
    type Atom = f64;
}

impl CusolverScalar for Complex<f32> {
    type Atom = cudarc::cusolver::sys::cuComplex;
}

impl CusolverScalar for Complex<f64> {
    type Atom = cudarc::cusolver::sys::cuDoubleComplex;
}

#[cfg(test)]
mod tests {
    use super::Complex;

    /// The atom has the scalar's size: the library reads the same bytes.
    #[test]
    fn atom_has_the_scalar_size() {
        fn sizes<T: super::CusolverScalar>() -> (usize, usize) {
            (core::mem::size_of::<T>(), core::mem::size_of::<T::Atom>())
        }
        assert_eq!(sizes::<f32>(), (4, 4));
        assert_eq!(sizes::<f64>(), (8, 8));
        assert_eq!(sizes::<Complex<f32>>(), (8, 8));
        assert_eq!(sizes::<Complex<f64>>(), (16, 16));
    }
}
