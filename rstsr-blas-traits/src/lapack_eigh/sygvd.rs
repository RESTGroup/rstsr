use crate::prelude_dev::*;
use rstsr_core::prelude_dev::*;

pub trait SYGVDDriverAPI<T>
where
    T: BlasFloat,
{
    unsafe fn driver_sygvd(
        order: FlagOrder,
        itype: blas_int,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut T,
        lda: usize,
        b: *mut T,
        ldb: usize,
        w: *mut T::Real,
    ) -> blas_int;
}

#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct SYGVD_<'a, 'b, B, T>
where
    T: BlasFloat,
    B: DeviceAPI<T>,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, B, Ix2>,
    #[builder(setter(into))]
    pub b: TensorReference<'b, T, B, Ix2>,

    #[builder(setter(into), default = "1")]
    pub itype: blas_int,
    #[builder(setter(into), default = "'V'")]
    pub jobz: char,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, B, T> SYGVD_<'a, '_, B, T>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T> + SYGVDDriverAPI<T>,
{
    pub fn internal_run(self) -> Result<(Tensor<T::Real, B, Ix1>, TensorMutable<'a, T, B, Ix2>)> {
        let Self { a, b, itype, jobz, uplo } = self;

        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let mut b = overwritable_convert_with_order(b, order)?;

        let n = a.view().nrow();
        rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout)?;
        rstsr_assert_eq!(b.view().shape(), &[n, n], InvalidLayout)?;

        // empty A: no eigenvalues
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            return Ok((w, a.clone_to_mut()));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let ldb = b.view().testify_ld(order, "B")?;
        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_a = a.view_mut().as_mut_ptr();
        let ptr_b = b.view_mut().as_mut_ptr();
        let ptr_w = w.as_mut_ptr();

        // run driver
        // Deferred improvement, recorded not done: a row-major operand pays the
        // driver's pack (two n x n scratches, four transpositions). A Hermitian `a`
        // read as column-major is `a` (conj-augmented), so calling the routine
        // on the caller's buffer with `uplo` flipped needs no scratch; the
        // eigenvectors come back transposed and need one more in-place pass.
        // A deviation from the LAPACKE bridge for a triangle-inconsistent `a`;
        // wants parity evidence on every BLAS device first.
        let info = unsafe { B::driver_sygvd(order, itype, jobz, uplo, n, ptr_a, lda, ptr_b, ldb, ptr_w) };
        map_lapack_info(info, "Lapack SYGVD")?;

        Ok((w, a.clone_to_mut()))
    }

    pub fn run(self) -> Result<(Tensor<T::Real, B, Ix1>, TensorMutable<'a, T, B, Ix2>)> {
        self.internal_run()
    }
}

pub type SYGVD<'a, 'b, B, T> = SYGVD_Builder<'a, 'b, B, T>;
pub type SSYGVD<'a, 'b, B> = SYGVD<'a, 'b, B, f32>;
pub type DSYGVD<'a, 'b, B> = SYGVD<'a, 'b, B, f64>;
pub type CHEGVD<'a, 'b, B> = SYGVD<'a, 'b, B, Complex<f32>>;
pub type ZHEGVD<'a, 'b, B> = SYGVD<'a, 'b, B, Complex<f64>>;
