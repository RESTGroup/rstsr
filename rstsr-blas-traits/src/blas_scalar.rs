use half::{bf16, f16};
use num::complex::ComplexFloat;
use num::{Complex, FromPrimitive, Num};
use rstsr_dtype_traits::{DTypeIntoFloatAPI, ExtNum, ExtReal};
use std::ffi::c_void;
use std::ops::*;

pub trait BlasScalar: Num + Clone {
    type FFI;
    type Scalar;
}

impl BlasScalar for f32 {
    type FFI = f32;
    type Scalar = f32;
}

impl BlasScalar for f64 {
    type FFI = f64;
    type Scalar = f64;
}

impl BlasScalar for Complex<f32> {
    type FFI = c_void;
    type Scalar = *const c_void;
}

impl BlasScalar for Complex<f64> {
    type FFI = c_void;
    type Scalar = *const c_void;
}

impl BlasScalar for f16 {
    type FFI = f16;
    type Scalar = f16;
}

impl BlasScalar for bf16 {
    type FFI = bf16;
    type Scalar = bf16;
}

pub trait BlasFloat:
    BlasScalar
    + DTypeIntoFloatAPI<FloatType = Self>
    + ComplexFloat<Real: ExtReal + DTypeIntoFloatAPI<FloatType = Self::Real> + FromPrimitive>
    + FromPrimitive
    + Send
    + Sync
    + Div<Self::Real, Output = Self>
    + DivAssign<Self::Real>
    + Mul<Self::Real, Output = Self>
    + ExtNum<AbsOut = Self::Real>
{
    /// Reinterpret a complex value as this scalar: identity for the complex
    /// dtypes; the keep-it-real projection for the real ones (the matrix
    /// function kernels only produce exactly-real values there, or values
    /// whose imaginary part is meaningful only under the complex dtypes).
    fn scalar_from_complex(z: Complex<Self::Real>) -> Self;
}

impl BlasFloat for f32 {
    fn scalar_from_complex(z: Complex<f32>) -> Self {
        z.re
    }
}
impl BlasFloat for f64 {
    fn scalar_from_complex(z: Complex<f64>) -> Self {
        z.re
    }
}
impl BlasFloat for Complex<f32> {
    fn scalar_from_complex(z: Complex<f32>) -> Self {
        z
    }
}
impl BlasFloat for Complex<f64> {
    fn scalar_from_complex(z: Complex<f64>) -> Self {
        z
    }
}
impl BlasFloat for f16 {
    fn scalar_from_complex(z: Complex<f16>) -> Self {
        z.re
    }
}
impl BlasFloat for bf16 {
    fn scalar_from_complex(z: Complex<bf16>) -> Self {
        z.re
    }
}
