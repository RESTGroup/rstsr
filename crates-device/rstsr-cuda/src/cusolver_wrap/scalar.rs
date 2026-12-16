//! The type facts every cuSOLVER entry needs for a scalar: the FFI atom type.

use crate::dtype::CudaDType;
use cudarc::cusolver::sys::cudaDataType;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use num::Complex;

/// The scalars the typed cuSOLVER entries cover: the real and complex floats.
pub trait CusolverScalar: CudaDType {
    /// The FFI atom type this scalar is passed as: itself, or cudarc's
    /// complex type of the same size (pointer casts only). cudarc declares
    /// that pair once per library, so it is another type than cuBLAS's.
    type Atom;
    /// The generic-API `dataType` of the operand.
    const CUDA_DATA_TYPE: cudaDataType;
    /// The generic-API `dataTypeW`: the eigenvalue type, the scalar's real
    /// type.
    const CUDA_W_TYPE: cudaDataType;
    /// The generic-API `computeType`: the operand's type category, complex
    /// included (the convention the reference implementations use).
    const CUDA_COMPUTE_TYPE: cudaDataType;
    /// Whether the scalar is one of the complex dtypes: the routines whose
    /// real and complex semantics differ (a symmetric factorization against a
    /// Hermitian one) branch on it.
    const IS_COMPLEX: bool;
    /// The compute-policy output tag of this scalar.
    const OUTPUT_TYPE: crate::compute_mode::OutputType;
}

impl CusolverScalar for f32 {
    type Atom = f32;
    const CUDA_DATA_TYPE: cudaDataType = cudaDataType::CUDA_R_32F;
    const CUDA_W_TYPE: cudaDataType = cudaDataType::CUDA_R_32F;
    const CUDA_COMPUTE_TYPE: cudaDataType = cudaDataType::CUDA_R_32F;
    const IS_COMPLEX: bool = false;
    const OUTPUT_TYPE: crate::compute_mode::OutputType = crate::compute_mode::OutputType::F32;
}

impl CusolverScalar for f64 {
    type Atom = f64;
    const CUDA_DATA_TYPE: cudaDataType = cudaDataType::CUDA_R_64F;
    const CUDA_W_TYPE: cudaDataType = cudaDataType::CUDA_R_64F;
    const CUDA_COMPUTE_TYPE: cudaDataType = cudaDataType::CUDA_R_64F;
    const IS_COMPLEX: bool = false;
    const OUTPUT_TYPE: crate::compute_mode::OutputType = crate::compute_mode::OutputType::F64;
}

impl CusolverScalar for Complex<f32> {
    type Atom = cudarc::cusolver::sys::cuComplex;
    const CUDA_DATA_TYPE: cudaDataType = cudaDataType::CUDA_C_32F;
    const CUDA_W_TYPE: cudaDataType = cudaDataType::CUDA_R_32F;
    const CUDA_COMPUTE_TYPE: cudaDataType = cudaDataType::CUDA_C_32F;
    const IS_COMPLEX: bool = true;
    const OUTPUT_TYPE: crate::compute_mode::OutputType = crate::compute_mode::OutputType::C32;
}

impl CusolverScalar for Complex<f64> {
    type Atom = cudarc::cusolver::sys::cuDoubleComplex;
    const CUDA_DATA_TYPE: cudaDataType = cudaDataType::CUDA_C_64F;
    const CUDA_W_TYPE: cudaDataType = cudaDataType::CUDA_R_64F;
    const CUDA_COMPUTE_TYPE: cudaDataType = cudaDataType::CUDA_C_64F;
    const IS_COMPLEX: bool = true;
    const OUTPUT_TYPE: crate::compute_mode::OutputType = crate::compute_mode::OutputType::C64;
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

    /// Every scalar names its own output tag.
    #[test]
    fn output_types_match_the_scalars() {
        assert_eq!(<f32 as super::CusolverScalar>::OUTPUT_TYPE, crate::compute_mode::OutputType::F32);
        assert_eq!(<f64 as super::CusolverScalar>::OUTPUT_TYPE, crate::compute_mode::OutputType::F64);
        assert_eq!(<Complex<f32> as super::CusolverScalar>::OUTPUT_TYPE, crate::compute_mode::OutputType::C32);
        assert_eq!(<Complex<f64> as super::CusolverScalar>::OUTPUT_TYPE, crate::compute_mode::OutputType::C64);
    }
}
