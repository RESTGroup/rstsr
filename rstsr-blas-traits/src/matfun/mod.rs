//! Matrix-function kernels over LAPACK buffers: 1:1 ports of the SciPy 1.18.1
//! algorithms.

use crate::blas_scalar::BlasFloat;
use crate::lapack_eig::TRSYL;
use crate::trait_def::LapackDriverAPI;
use num::Complex;
use rstsr_core::prelude::*;
use rstsr_core::prelude_dev::*;

pub use crate::blas_int;

pub mod fracpow;
pub mod funm;
pub mod gauss_legendre;
pub mod inv_ssq;
pub mod logm;
pub mod rsf2csf;
pub mod sqrtm;
pub mod sqrtm_triu;

pub use fracpow::{
    fractional_power_pade, fractional_power_pade_constant, fractional_power_superdiag_entry,
    remainder_matrix_power_triu,
};
pub use funm::{maybe_real, parlett_recurrence};
pub use gauss_legendre::gauss_legendre_nodes;
pub use inv_ssq::{briggs_helper, inverse_squaring_helper};
pub use logm::{logm_superdiag_entry, logm_triu, unwindk};
pub use rsf2csf::{eigenvalues_of_complex_2x2, rsf2csf};
pub use sqrtm::{real_schur_to_complex, sqrtm_2x2_complex, sqrtm_2x2_real, sqrtm_recursion, sqrtm_recursion_complex};
pub use sqrtm_triu::sqrtm_triu;
pub use triangular::{
    has_2x2_blocks, is_quasi_upper_triangular, is_schur_form, is_upper_triangular, spectrum_of_real_quasi_triangular,
};
pub mod triangular;

/* #region raw-buffer helpers shared by the kernels */

/// Solve `A X + X B = scale C` for tight column-major blocks through the
/// `?TRSYL` builder (`isgn = 1`, no transposes). Returns the solution, the
/// scale factor and the raw `info` (a nonzero info still leaves the scaled
/// solution in place — the caller applies `scale`).
pub(crate) fn trsyl_block<T, B>(
    a: &[T],
    n1: usize,
    b: &[T],
    n2: usize,
    c: &[T],
    device: &B,
) -> Result<(Vec<T>, T::Real, blas_int)>
where
    T: BlasFloat,
    B: LapackDriverAPI<T>,
{
    let a_t = asarray_f((a.to_vec(), [n1, n1].f(), device))?.into_dim::<Ix2>();
    let b_t = asarray_f((b.to_vec(), [n2, n2].f(), device))?.into_dim::<Ix2>();
    let mut c_t = asarray_f((c.to_vec(), [n1, n2].f(), device))?.into_dim::<Ix2>();
    let (x, scale, info) = TRSYL::default().a(a_t.view()).b(b_t.view()).c(c_t.view_mut()).build()?.run_with_info()?;
    Ok((x.into_owned().raw().clone(), scale, info))
}

/// The `(i, j)` entry of a column-major buffer with the leading dimension
/// `ld`.
pub(crate) fn at<T>(buf: &[T], ld: usize, i: usize, j: usize) -> &T {
    &buf[i + j * ld]
}

#[inline]
pub(crate) fn at_mut<T>(buf: &mut [T], ld: usize, i: usize, j: usize) -> &mut T {
    &mut buf[i + j * ld]
}

/// Build a kernel scalar from a complex value (the real dtypes take the
/// real part — the kernels only produce exactly-real values for the real
/// dtypes' keep-it-real branches).
pub trait ScalarOfComplex: BlasFloat {
    fn scalar_from_complex(z: Complex<Self::Real>) -> Self;
}

impl ScalarOfComplex for f32 {
    fn scalar_from_complex(z: Complex<f32>) -> Self {
        z.re
    }
}

impl ScalarOfComplex for f64 {
    fn scalar_from_complex(z: Complex<f64>) -> Self {
        z.re
    }
}

impl ScalarOfComplex for Complex<f32> {
    fn scalar_from_complex(z: Complex<f32>) -> Self {
        z
    }
}

impl ScalarOfComplex for Complex<f64> {
    fn scalar_from_complex(z: Complex<f64>) -> Self {
        z
    }
}

/// The tight column-major product of two tight column-major buffers.
pub(crate) fn matmul_tight<T, B>(a: &[T], ma: usize, na: usize, b: &[T], nb: usize, device: &B) -> Result<Vec<T>>
where
    T: BlasFloat,
    B: DeviceAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceRawAPI<MaybeUninit<T>, Raw = Vec<MaybeUninit<T>>>
        + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>,
{
    let a_t = asarray_f((a.to_vec(), [ma, na].f(), device))?.into_dim::<Ix2>();
    let b_t = asarray_f((b.to_vec(), [na, nb].f(), device))?.into_dim::<Ix2>();
    let c = matmul_f(a_t.view(), b_t.view())?;
    Ok(c.raw().clone())
}

/* #endregion */
