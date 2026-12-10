//! The CUDA `GESV_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::gesv` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls is
//! `driver_impl/cusolver/solve/gesv.rs`; the seam trait below is the CPU's
//! `GESVDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The device cannot read `info` back, so a singular `U` (`info > 0`) fails the
//! operands through the slot's `AnyNonzero` rule and is recorded in the
//! stream's poison slot, exactly as the CPU's `map_lapack_info` fails the run.
//! `nrhs == 0` factorizes only: the CPU thunk's scratch for a zero-column `B`
//! exists for the library's argument slice, which the device's call does not
//! take.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::linalg::pivots::ipiv_to_zero_based;
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `GESVDriverAPI`, the seam between the builder and the
/// translation: the factorization and the solve of the two operands.
pub trait CusolverGesvDriverAPI<T: CudaBlasFloat> {
    /// Factor `a` in place and solve `a x = b` with the factors, enqueued on
    /// the device's stream; `ipiv` (the library's 1-based `i64`, narrowed to
    /// the seam's `i32`) and `info` are written on the device.
    ///
    /// # Safety
    /// `a` a live `n x n` operand and `b` a live `n x nrhs` operand on the
    /// device's stream; `ipiv` `n` integers.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_gesv(
        device: &DeviceCuda,
        order: FlagOrder,
        n: usize,
        nrhs: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        ldb: usize,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `GESV_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct GESV_<'a, 'b, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    #[builder(setter(into))]
    pub b: TensorReference<'b, T, DeviceCuda, Ix2>,
}

impl<'a, 'b, T> GESV_<'a, 'b, T>
where
    T: CudaBlasFloat + CusolverScalar,
    DeviceCuda: CusolverGesvDriverAPI<T>,
{
    /// Factor `a` and solve `a x = b` (the CPU builder's contract): both
    /// operands are written through; the solution replaces `b` and `ipiv` is
    /// 0-based.
    #[allow(clippy::type_complexity)]
    pub fn internal_run(
        self,
    ) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>, TensorMutable2<'b, T, DeviceCuda>)>
    {
        let Self { a, b } = self;

        let device = a.device().clone();
        let mut b = overwritable_convert(b)?;
        let order = get_output_order(&[], &[(b.c_prefer(), b.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;

        let [n, nrhs] = *b.view().shape();
        rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout, "GESV: A shape")?;

        // empty system: nothing is factored and nothing is solved
        if n == 0 {
            let ipiv = unsafe { empty_f(([n], &device))?.into_dim::<Ix1>() };
            return Ok((a.clone_to_mut(), ipiv, b.clone_to_mut()));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let mut ipiv = unsafe { empty_f(([n], &device))?.into_dim::<Ix1>() };

        // B is not accessed when nrhs == 0, so its leading dimension is the
        // smallest each order allows rather than the buffer's
        let ldb = if nrhs == 0 {
            match order {
                RowMajor => 1,
                ColMajor => n.max(1),
            }
        } else {
            b.view().testify_ld(order, "B")?
        };

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack GESV", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live n x n operand, `b` a live n x nrhs one
        unsafe { DeviceCuda::driver_gesv(&device, order, n, nrhs, &mut a, lda, &mut ipiv, &mut b, ldb, &info)? };
        info.report(&device, a.view())?;
        // `b` is the solution output: a failed factorization must NaN-fill it
        // too, or the caller reads the RHS back as the answer
        info.report(&device, b.view())?;

        // rust is 0-indexed
        ipiv_to_zero_based(&device, ipiv.view_mut())?;

        Ok((a.clone_to_mut(), ipiv, b.clone_to_mut()))
    }

    #[allow(clippy::type_complexity)]
    pub fn run(
        self,
    ) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>, TensorMutable2<'b, T, DeviceCuda>)>
    {
        self.internal_run()
    }
}

pub type GESV<'a, 'b, T> = GESV_Builder<'a, 'b, T>;
pub type SGESV<'a, 'b> = GESV<'a, 'b, f32>;
pub type DGESV<'a, 'b> = GESV<'a, 'b, f64>;
pub type CGESV<'a, 'b> = GESV<'a, 'b, Complex<f32>>;
pub type ZGESV<'a, 'b> = GESV<'a, 'b, Complex<f64>>;
