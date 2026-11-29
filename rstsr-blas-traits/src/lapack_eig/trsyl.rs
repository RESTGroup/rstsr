use crate::prelude_dev::*;
use num::{Complex, One, Zero};
use rstsr_core::prelude_dev::*;

/// Driver of the Sylvester equation solver `?TRSYL`: the quasi-triangular
/// operands `A` (`m x m`) and `B` (`n x n`), the `m x n` right-hand side `C`
/// and the signs are all caller-supplied (no fixed parts).
pub trait TRSYLDriverAPI<T>
where
    T: BlasFloat,
{
    /// `c` is overwritten by the scaled solution `X` of
    /// `op(A) X + isgn X op(B) = scale C` (the caller multiplies it out by
    /// `scale`). `info > 0` reports a singular pair `(A, B)` — the scaled
    /// solution is still computed and written.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_trsyl(
        order: FlagOrder,
        trana: char,
        tranb: char,
        isgn: blas_int,
        m: usize,
        n: usize,
        a: *const T,
        lda: usize,
        b: *const T,
        ldb: usize,
        c: *mut T,
        ldc: usize,
        scale: *mut T::Real,
    ) -> blas_int;
}

#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct TRSYL_<'a, 'b, 'c, B, T>
where
    T: BlasFloat,
    B: DeviceAPI<T>,
{
    pub a: TensorView<'a, T, B, Ix2>,
    pub b: TensorView<'b, T, B, Ix2>,
    #[builder(setter(into))]
    pub c: TensorReference<'c, T, B, Ix2>,
    #[builder(setter(into), default = "NoTrans")]
    pub trana: FlagTrans,
    #[builder(setter(into), default = "NoTrans")]
    pub tranb: FlagTrans,
    #[builder(setter(into), default = "1")]
    pub isgn: blas_int,
}

impl<'a, 'b, 'c, B, T> TRSYL_<'a, 'b, 'c, B, T>
where
    T: BlasFloat,
    B: BlasDriverBaseAPI<T> + TRSYLDriverAPI<T>,
{
    /// Solve the Sylvester equation: the solution in the consumed `C`
    /// buffer and the scale factor, with the raw `info`. `info > 0` ("the
    /// pair `(A, B)` is singular") is a valid result — the scaled solution
    /// is still computed; only `info < 0` and the bridge sentinels are
    /// mapped here. The caller multiplies the solution out by `scale`.
    pub fn run_with_info(self) -> Result<(TensorMutable2<'c, T, B>, T::Real, blas_int)> {
        let Self { a, b, c, trana, tranb, isgn } = self;

        let device = c.device().clone();
        rstsr_assert!(
            device.same_device(a.device()) && device.same_device(b.device()),
            DeviceMismatch,
            "Lapack TRSYL: the operands are on different devices"
        )?;

        // one order per call: the in-place solution `C` is the first-class
        // tag, `A` and `B` vote
        let order = get_output_order(
            &[Some((c.c_prefer(), c.f_prefer()))],
            &[(a.c_prefer(), a.f_prefer()), (b.c_prefer(), b.f_prefer())],
            device.default_order(),
        );

        let [m, ma2] = *a.shape();
        rstsr_assert_eq!(m, ma2, InvalidLayout, "Lapack TRSYL: A must be square, got {m}x{ma2}")?;
        let [n, nb2] = *b.shape();
        rstsr_assert_eq!(n, nb2, InvalidLayout, "Lapack TRSYL: B must be square, got {n}x{nb2}")?;
        let [mc, nc] = *c.shape();
        rstsr_assert_eq!((mc, nc), (m, n), InvalidLayout, "Lapack TRSYL: C must be {m}x{n}, got {mc}x{nc}")?;

        // the read-only operands are copied into the call order; the
        // solution is written in place (the input's own storage when its
        // layout matches the call order, a work buffer written back at the
        // call site otherwise)
        let a = a.into_contig_f(order)?;
        let b = b.into_contig_f(order)?;
        let mut c = overwritable_convert_with_order(c, order)?;

        // empty `C` (`m == 0` or `n == 0`): no driver call
        if m == 0 || n == 0 {
            return Ok((c.clone_to_mut(), T::Real::one(), 0));
        }

        let trana_c: char = match trana {
            FlagTrans::N => 'N',
            FlagTrans::T => 'T',
            FlagTrans::C => 'C',
            _ => rstsr_invalid!("Lapack TRSYL: trana must be one of N, T, C")?,
        };
        let tranb_c: char = match tranb {
            FlagTrans::N => 'N',
            FlagTrans::T => 'T',
            FlagTrans::C => 'C',
            _ => rstsr_invalid!("Lapack TRSYL: tranb must be one of N, T, C")?,
        };

        let lda = a.view().testify_ld(order, "A")?;
        let ldb = b.view().testify_ld(order, "B")?;
        let ldc = c.view().testify_ld(order, "C")?;
        let mut scale = T::Real::zero();

        // run driver
        let info = unsafe {
            B::driver_trsyl(
                order,
                trana_c,
                tranb_c,
                isgn,
                m,
                n,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.view_mut().as_mut_ptr(),
                ldc,
                &mut scale,
            )
        };
        if info < 0 {
            map_lapack_info(info, "Lapack TRSYL")?;
        }

        Ok((c.clone_to_mut(), scale, info))
    }

    /// Solve the Sylvester equation; a singular pair (`info > 0`) is an
    /// error like every other nonzero `info`.
    pub fn internal_run(self) -> Result<(TensorMutable2<'c, T, B>, T::Real)> {
        let (c, scale, info) = self.run_with_info()?;
        map_lapack_info(info, "Lapack TRSYL")?;
        Ok((c, scale))
    }

    pub fn run(self) -> Result<(TensorMutable2<'c, T, B>, T::Real)> {
        self.internal_run()
    }
}

pub type TRSYL<'a, 'b, 'c, B, T> = TRSYL_Builder<'a, 'b, 'c, B, T>;
pub type STRSYL<'a, 'b, 'c, B> = TRSYL<'a, 'b, 'c, B, f32>;
pub type DTRSYL<'a, 'b, 'c, B> = TRSYL<'a, 'b, 'c, B, f64>;
pub type CTRSYL<'a, 'b, 'c, B> = TRSYL<'a, 'b, 'c, B, Complex<f32>>;
pub type ZTRSYL<'a, 'b, 'c, B> = TRSYL<'a, 'b, 'c, B, Complex<f64>>;
