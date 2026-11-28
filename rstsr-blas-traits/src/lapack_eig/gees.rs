use crate::lapack_eig::ComplexEigvals;
use crate::prelude_dev::*;
use rstsr_core::prelude_dev::*;

/// Driver of the unsorted Schur decomposition `?GEES` (`SORT = 'N'`, no
/// selection callback): the fixed parts are constants inside the thunks.
pub trait GEESDriverAPI<T>
where
    T: BlasFloat,
{
    /// `a` is destroyed (holds the Schur form `T`). For a real `T` the vendor
    /// implementation packs the complex `w` slot from LAPACK's `WR`/`WI`;
    /// `vs` is not referenced when `jobvs` is `'N'`.
    unsafe fn driver_gees(
        order: FlagOrder,
        jobvs: char,
        n: usize,
        a: *mut T,
        lda: usize,
        w: *mut Complex<T::Real>,
        vs: *mut T,
        ldvs: usize,
    ) -> blas_int;
}

#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct GEES_<'a, B, T>
where
    T: BlasFloat,
    B: DeviceAPI<T>,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, B, Ix2>,
    /// Compute the Schur vectors (`Z`); defaults to `true`.
    #[builder(setter(into), default = "true")]
    pub vectors: bool,
}

impl<'a, B, T> GEES_<'a, B, T>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T> + GEESDriverAPI<T>,
{
    /// Run `?GEES`: the Schur form in the consumed buffer, the spectrum and
    /// the optional Schur vectors, all in the call order. An owned or
    /// `view_mut()` input is consumed as scratch and destroyed (an off-order
    /// layout is written back from a work buffer); any other input is
    /// decomposed from a copy and left intact.
    pub fn internal_run(self) -> Result<(TensorMutable2<'a, T, B>, ComplexEigvals<B, T>, Option<Tensor<T, B, Ix2>>)> {
        let Self { a, vectors } = self;

        let device = a.device().clone();
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;

        let [n, m] = *a.view().shape();
        rstsr_assert_eq!(n, m, InvalidLayout, "Lapack GEES: A must be square, got {n} x {m}")?;

        // empty A: no spectrum, empty Schur vectors (the driver is not called)
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            let vs = if vectors { Some(zeros_f(([0, 0], &device))?.into_dim::<Ix2>()) } else { None };
            return Ok((a.clone_to_mut(), w, vs));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let ptr_a = a.view_mut().as_mut_ptr();
        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_w = w.as_mut_ptr();
        let mut vs = if vectors { Some(unsafe { empty_f(([n, n], order, &device))?.into_dim::<Ix2>() }) } else { None };
        let (ptr_vs, ldvs) = match vs.as_mut() {
            Some(v) => (v.view_mut().as_mut_ptr(), v.view().testify_ld(order, "VS")?),
            None => (std::ptr::null_mut(), 1),
        };

        // run driver
        let info =
            unsafe { B::driver_gees(order, if vectors { 'V' } else { 'N' }, n, ptr_a, lda, ptr_w, ptr_vs, ldvs) };
        map_lapack_info(info, "Lapack GEES")?;

        Ok((a.clone_to_mut(), w, vs))
    }

    pub fn run(self) -> Result<(TensorMutable2<'a, T, B>, ComplexEigvals<B, T>, Option<Tensor<T, B, Ix2>>)> {
        self.internal_run()
    }
}

pub type GEES<'a, B, T> = GEES_Builder<'a, B, T>;
pub type SGEES<'a, B> = GEES<'a, B, f32>;
pub type DGEES<'a, B> = GEES<'a, B, f64>;
pub type CGEES<'a, B> = GEES<'a, B, Complex<f32>>;
pub type ZGEES<'a, B> = GEES<'a, B, Complex<f64>>;
