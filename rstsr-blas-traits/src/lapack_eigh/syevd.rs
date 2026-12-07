use crate::prelude_dev::*;
use rstsr_core::prelude_dev::*;

pub trait SYEVDDriverAPI<T>
where
    T: BlasFloat,
{
    unsafe fn driver_syevd(
        order: FlagOrder,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: *mut T,
        lda: usize,
        w: *mut T::Real,
    ) -> blas_int;
}

#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct SYEVD_<'a, B, T>
where
    T: BlasFloat,
    B: DeviceAPI<T>,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, B, Ix2>,

    #[builder(setter(into), default = "'V'")]
    pub jobz: char,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, B, T> SYEVD_<'a, B, T>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T> + SYEVDDriverAPI<T>,
{
    pub fn internal_run(self) -> Result<(Tensor<T::Real, B, Ix1>, TensorMutable<'a, T, B, Ix2>)> {
        let Self { a, jobz, uplo } = self;

        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let mut a = overwritable_convert(a)?;
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        let [n, m] = *a.view().shape();
        rstsr_assert_eq!(n, m, InvalidLayout)?;

        // empty A: no eigenvalues
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            return Ok((w, a.clone_to_mut()));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_a = a.view_mut().as_mut_ptr();
        let ptr_w = w.as_mut_ptr();

        // run driver
        // Deferred improvement, recorded not done: a row-major operand pays the
        // driver's pack (one n x n scratch, two transpositions). A Hermitian `a`
        // read as column-major is `a` (conj-augmented), so calling the routine
        // on the caller's buffer with `uplo` flipped needs no scratch; the
        // eigenvectors come back transposed and need one more in-place pass.
        // A deviation from the LAPACKE bridge for a triangle-inconsistent `a`;
        // wants parity evidence on every BLAS device first.
        let info = unsafe { B::driver_syevd(order, jobz, uplo, n, ptr_a, lda, ptr_w) };
        map_lapack_info(info, "Lapack SYEVD")?;

        Ok((w, a.clone_to_mut()))
    }

    pub fn run(self) -> Result<(Tensor<T::Real, B, Ix1>, TensorMutable<'a, T, B, Ix2>)> {
        self.internal_run()
    }
}

pub type SYEVD<'a, B, T> = SYEVD_Builder<'a, B, T>;
pub type SSYEVD<'a, B> = SYEVD<'a, B, f32>;
pub type DSYEVD<'a, B> = SYEVD<'a, B, f64>;
pub type CHEEVD<'a, B> = SYEVD<'a, B, Complex<f32>>;
pub type ZHEEVD<'a, B> = SYEVD<'a, B, Complex<f64>>;
