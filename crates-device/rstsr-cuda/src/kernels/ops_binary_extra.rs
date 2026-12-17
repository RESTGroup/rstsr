//! Rem, bitwise, shift, and compound-assign device-op impls (B1–B3).
//!
//! Split out of `operators.rs` for file size; same impl conventions.

use crate::buffer::CudaBuffer;
use crate::dtype::{is_signed_int_cname, CudaArith, CudaBitwise, CudaComplexFrom, CudaDType, CudaInt};
use crate::kernels::elementwise;
use crate::prelude_dev::*;
use rstsr_dtype_traits::DTypePromoteAPI;

// /* #region rem + bitwise + shifts (B1/B2) */
/// `rem`: dividend-sign int `%` with zero/minimum guards, NumPy float remainder
/// (sign-of-divisor), Gaussian complex remainder — `exprs::rem`
/// carries the dispatch. Bounds follow the CPU's `Rem` table: all
/// `CudaArith` dtypes (complex included; num-complex has `Rem`).
impl<TA, TB, TC, D> OpRemAPI<TA, TB, TC, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
    TC: CudaDType + CudaArith,
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    D: DimAPI,
{
    fn op_mutc_refa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TC::CNAME, "a[ia]", "b[ib]")?;
        elementwise::binary_launch::<TC, TA, TB>(self, c, lc, a, la, b, lb, &expr)
    }

    fn op_mutc_refa_numb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: TB,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TC::CNAME, "t[it]", "v")?;
        elementwise::scalar_launch::<TC, TA, TB>(self, c, lc, a, la, &b, &expr)
    }

    fn op_mutc_numa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<D>,
        a: TA,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TC::CNAME, "v", "t[it]")?;
        elementwise::scalar_launch::<TC, TB, TA>(self, c, lc, b, lb, &a, &expr)
    }
}

/// Bitwise or/and/xor on `CudaBitwise` (integer widths plus bool; C
/// promotes bool to int and demotes the store, matching Rust's bool ops).
macro_rules! impl_bitwise_cuda {
    ($OpAPI:ident, $opchar:expr) => {
        impl<TA, TB, TC, D> $OpAPI<TA, TB, TC, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
                + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
            TC: CudaDType + CudaBitwise,
            TA: CudaDType + CudaBitwise,
            TB: CudaDType + CudaBitwise,
            D: DimAPI,
        {
            fn op_mutc_refa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TC>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = format!("(a[ia] {} b[ib])", $opchar);
                elementwise::binary_launch::<TC, TA, TB>(self, c, lc, a, la, b, lb, &expr)
            }

            fn op_mutc_refa_numb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TC>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: TB,
            ) -> Result<()> {
                let expr = format!("(t[it] {} v)", $opchar);
                elementwise::scalar_launch::<TC, TA, TB>(self, c, lc, a, la, &b, &expr)
            }

            fn op_mutc_numa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TC>>,
                lc: &Layout<D>,
                a: TA,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = format!("(v {} t[it])", $opchar);
                elementwise::scalar_launch::<TC, TB, TA>(self, c, lc, b, lb, &a, &expr)
            }
        }
    };
}

impl_bitwise_cuda!(OpBitOrAPI, "|");
impl_bitwise_cuda!(OpBitAndAPI, "&");
impl_bitwise_cuda!(OpBitXorAPI, "^");

/// Shifts: mask the shift count to the width (NumPy masking; Rust
/// release-mode x86 semantics) — documented divergence from Rust's
/// overflow panic in debug builds.
macro_rules! impl_shift_cuda {
    ($OpAPI:ident, $opchar:expr) => {
        impl<TA, TB, TC, D> $OpAPI<TA, TB, TC, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
                + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
            TC: CudaDType + CudaInt,
            TA: CudaDType + CudaInt,
            TB: CudaDType + CudaInt,
            D: DimAPI,
        {
            fn op_mutc_refa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TC>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TC>() * 8;
                let expr = format!("(a[ia] {} (b[ib] & {}))", $opchar, bits - 1);
                elementwise::binary_launch::<TC, TA, TB>(self, c, lc, a, la, b, lb, &expr)
            }

            fn op_mutc_refa_numb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TC>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: TB,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TC>() * 8;
                let expr = format!("(t[it] {} (v & {}))", $opchar, bits - 1);
                elementwise::scalar_launch::<TC, TA, TB>(self, c, lc, a, la, &b, &expr)
            }

            fn op_mutc_numa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TC>>,
                lc: &Layout<D>,
                a: TA,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TC>() * 8;
                let expr = format!("(v {} (t[it] & {}))", $opchar, bits - 1);
                elementwise::scalar_launch::<TC, TB, TA>(self, c, lc, b, lb, &a, &expr)
            }
        }
    };
}

impl_shift_cuda!(OpShlAPI, "<<");
impl_shift_cuda!(OpShrAPI, ">>");

// /* #endregion */
// /* #region compound assigns (B3) */
/// Arithmetic compound assigns (float-capable: add/sub/mul/div).
macro_rules! impl_assign_arith_cuda {
    ($OpAssignAPI:ident, $opchar:expr) => {
        impl<TA, TB, D> $OpAssignAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaArith,
            TB: CudaDType + CudaArith,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                a: &mut CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "b[ib]");
                elementwise::binary_assign_launch::<TA, TB>(self, a, la, b, lb, &expr)
            }

            fn op_muta_numb(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>, b: TB) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "v");
                elementwise::scalar_assign_launch::<TA, TB>(self, a, la, &b, &expr)
            }
        }
    };
}

impl_assign_arith_cuda!(OpAddAssignAPI, '+');
impl_assign_arith_cuda!(OpSubAssignAPI, '-');
impl_assign_arith_cuda!(OpMulAssignAPI, '*');
impl_assign_arith_cuda!(OpDivAssignAPI, '/');

/// Bitwise compound assigns (`&=`/`|=`/`^=`; bool included).
macro_rules! impl_assign_int_cuda {
    ($OpAssignAPI:ident, $opchar:expr) => {
        impl<TA, TB, D> $OpAssignAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaBitwise,
            TB: CudaDType + CudaBitwise,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                a: &mut CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "b[ib]");
                elementwise::binary_assign_launch::<TA, TB>(self, a, la, b, lb, &expr)
            }

            fn op_muta_numb(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>, b: TB) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "v");
                elementwise::scalar_assign_launch::<TA, TB>(self, a, la, &b, &expr)
            }
        }
    };
}

impl_assign_int_cuda!(OpBitOrAssignAPI, '|');
impl_assign_int_cuda!(OpBitAndAssignAPI, '&');
impl_assign_int_cuda!(OpBitXorAssignAPI, '^');

/// `rem_assign`: float-capable (int dividend-sign `%`, NumPy float remainder,
/// or Gaussian complex remainder).
impl<TA, TB, D> OpRemAssignAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    D: DimAPI,
{
    fn op_muta_refb(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>, b: &CudaBuffer<TB>, lb: &Layout<D>) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "b[ib]")?;
        elementwise::binary_assign_launch::<TA, TB>(self, a, la, b, lb, &expr)
    }

    fn op_muta_numb(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>, b: TB) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "v")?;
        elementwise::scalar_assign_launch::<TA, TB>(self, a, la, &b, &expr)
    }
}

/// Shift assigns with the width-masked count.
macro_rules! impl_assign_shift_cuda {
    ($OpAssignAPI:ident, $opchar:expr) => {
        impl<TA, TB, D> $OpAssignAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaInt,
            TB: CudaDType + CudaInt,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                a: &mut CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TA>() * 8;
                let expr = format!("(t[it] {} (b[ib] & {}))", $opchar, bits - 1);
                elementwise::binary_assign_launch::<TA, TB>(self, a, la, b, lb, &expr)
            }

            fn op_muta_numb(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>, b: TB) -> Result<()> {
                let bits = core::mem::size_of::<TA>() * 8;
                let expr = format!("(t[it] {} (v & {}))", $opchar, bits - 1);
                elementwise::scalar_assign_launch::<TA, TB>(self, a, la, &b, &expr)
            }
        }
    };
}

impl_assign_shift_cuda!(OpShlAssignAPI, "<<");
impl_assign_shift_cuda!(OpShrAssignAPI, ">>");

// /* #region consuming binaries (a + b on owned tensors) */
//
// `OpLConsume*`/`OpRConsume*` are the traits behind `a + b` (as opposed to `&a + &b`), and they
// have exactly the same *device* signature as the compound assigns: read the destination, apply,
// write it back. The difference is only ownership at the tensor tier. So the three assign macros
// above are reused verbatim for the left-consuming family, and mirrored once for the
// right-consuming family, which is the one that differs — its destination is the *second* operand
// (`b = a op b`), so the expression order and the result type both swap.
//
// This was a real hole until it was found by a compile probe rather than by the trait census: the
// CPU device declares these traits through `#[duplicate_item]`, whose impl body is written against
// the bare name `OpAPI`, so a scan for `impl … for DeviceCpuSerial` sees neither side. `a + b`
// simply did not compile, while `&a + &b` did.
impl_assign_arith_cuda!(OpLConsumeAddAPI, '+');
impl_assign_arith_cuda!(OpLConsumeSubAPI, '-');
impl_assign_arith_cuda!(OpLConsumeMulAPI, '*');
impl_assign_arith_cuda!(OpLConsumeDivAPI, '/');
impl_assign_int_cuda!(OpLConsumeBitOrAPI, '|');
impl_assign_int_cuda!(OpLConsumeBitAndAPI, '&');
impl_assign_int_cuda!(OpLConsumeBitXorAPI, '^');
impl_assign_shift_cuda!(OpLConsumeShlAPI, "<<");
impl_assign_shift_cuda!(OpLConsumeShrAPI, ">>");

/// Right-consuming binaries: `b = a op b`, where `b` is the destination and `a` the left operand.
///
/// Same two kernels as the assign family, with the operand roles exchanged: the destination is the
/// *second* type parameter and the expression reads the source first. `sub`/`div` are why this
/// cannot just reuse the left-consuming macro — the two orders differ there.
macro_rules! impl_rconsume_arith_cuda {
    ($Trait:ident, $opchar:expr) => {
        impl<TA, TB, D> $Trait<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaArith,
            TB: CudaDType + CudaArith,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                b: &mut CudaBuffer<TB>,
                lb: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
            ) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TB::CNAME, "b[ib]", "t[it]");
                elementwise::binary_assign_launch::<TB, TA>(self, b, lb, a, la, &expr)
            }

            fn op_muta_numb(&self, b: &mut CudaBuffer<TB>, lb: &Layout<D>, a: TA) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TB::CNAME, "v", "t[it]");
                elementwise::scalar_assign_launch::<TB, TA>(self, b, lb, &a, &expr)
            }
        }
    };
}

impl_rconsume_arith_cuda!(OpRConsumeAddAPI, '+');
impl_rconsume_arith_cuda!(OpRConsumeSubAPI, '-');
impl_rconsume_arith_cuda!(OpRConsumeMulAPI, '*');
impl_rconsume_arith_cuda!(OpRConsumeDivAPI, '/');

/// Right-consuming bitwise: same exemption as the assign family — `CudaBitwise`, `bool` included.
macro_rules! impl_rconsume_int_cuda {
    ($Trait:ident, $opchar:expr) => {
        impl<TA, TB, D> $Trait<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaBitwise,
            TB: CudaDType + CudaBitwise,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                b: &mut CudaBuffer<TB>,
                lb: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
            ) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TB::CNAME, "b[ib]", "t[it]");
                elementwise::binary_assign_launch::<TB, TA>(self, b, lb, a, la, &expr)
            }

            fn op_muta_numb(&self, b: &mut CudaBuffer<TB>, lb: &Layout<D>, a: TA) -> Result<()> {
                let expr = crate::kernels::exprs::arith_bin($opchar, TA::CNAME, TB::CNAME, TB::CNAME, "v", "t[it]");
                elementwise::scalar_assign_launch::<TB, TA>(self, b, lb, &a, &expr)
            }
        }
    };
}

impl_rconsume_int_cuda!(OpRConsumeBitOrAPI, '|');
impl_rconsume_int_cuda!(OpRConsumeBitAndAPI, '&');
impl_rconsume_int_cuda!(OpRConsumeBitXorAPI, '^');

// /* #endregion */
// /* #endregion */
// /* #region promoting arithmetic (ext_add/sub/mul/div) */
/// Mixed-dtype arithmetic (`rt::ext_add` and friends): operands are cast to
/// the promotion result (`TA::Res`, the CPU table) in the kernel. Covers
/// integer/float and real/complex pairs; the same-dtype form is the
/// `TA::Res == TA == TB` case.
macro_rules! impl_ext_arith_cuda {
    ($OpAPI:ident, $opchar:expr) => {
        impl<TA, TB, D> $OpAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
                + DeviceRawAPI<MaybeUninit<TA::Res>, Raw = CudaBuffer<MaybeUninit<TA::Res>>>,
            TA: CudaDType + CudaComplexFrom + DTypePromoteAPI<TB>,
            TB: CudaDType + CudaComplexFrom,
            TA::Res: CudaDType + CudaComplexFrom,
            D: DimAPI,
        {
            type TOut = TA::Res;

            fn op_mutc_refa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let tc = <TA::Res as CudaDType>::CNAME;
                let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "a[ia]")?;
                let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "b[ib]")?;
                let expr = crate::kernels::exprs::arith_bin($opchar, tc, tc, tc, &x, &y);
                elementwise::binary_launch::<TA::Res, TA, TB>(self, c, lc, a, la, b, lb, &expr)
            }

            fn op_mutc_refa_numb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: TB,
            ) -> Result<()> {
                let tc = <TA::Res as CudaDType>::CNAME;
                let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "t[it]")?;
                let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "v")?;
                let expr = crate::kernels::exprs::arith_bin($opchar, tc, tc, tc, &x, &y);
                elementwise::scalar_launch::<TA::Res, TA, TB>(self, c, lc, a, la, &b, &expr)
            }

            fn op_mutc_numa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: TA,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let tc = <TA::Res as CudaDType>::CNAME;
                let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "v")?;
                let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "t[it]")?;
                let expr = crate::kernels::exprs::arith_bin($opchar, tc, tc, tc, &x, &y);
                elementwise::scalar_launch::<TA::Res, TB, TA>(self, c, lc, b, lb, &a, &expr)
            }
        }
    };
}

impl_ext_arith_cuda!(OpExtAddAPI, '+');
impl_ext_arith_cuda!(OpExtSubAPI, '-');
impl_ext_arith_cuda!(OpExtMulAPI, '*');
impl_ext_arith_cuda!(OpExtDivAPI, '/');

// /* #endregion */
// /* #region promoting bitwise and array-API shifts (ext_bit*/ext_shl/shr) */
/// Mixed-dtype bitwise (`rt::ext_bitand`/`ext_bitor`/`ext_bitxor`): both
/// operands are cast to the promotion result `TA::Res`, whose `CudaBitwise`
/// bound confines the result to bool and the integer widths — float,
/// complex and half stay excluded exactly where the CPU
/// `BitAnd<Output = Res>` bound excludes them.
macro_rules! impl_ext_bitwise_cuda {
    ($OpAPI:ident, $opchar:expr) => {
        impl<TA, TB, D> $OpAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
                + DeviceRawAPI<MaybeUninit<TA::Res>, Raw = CudaBuffer<MaybeUninit<TA::Res>>>,
            TA: CudaDType + DTypePromoteAPI<TB>,
            TB: CudaDType,
            TA::Res: CudaDType + CudaBitwise,
            D: DimAPI,
        {
            type TOut = TA::Res;

            fn op_mutc_refa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let tc = <TA::Res as CudaDType>::CNAME;
                let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "a[ia]")?;
                let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "b[ib]")?;
                let expr = format!("(({x}) {} ({y}))", $opchar);
                elementwise::binary_launch::<TA::Res, TA, TB>(self, c, lc, a, la, b, lb, &expr)
            }

            fn op_mutc_refa_numb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: TB,
            ) -> Result<()> {
                let tc = <TA::Res as CudaDType>::CNAME;
                let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "t[it]")?;
                let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "v")?;
                let expr = format!("(({x}) {} ({y}))", $opchar);
                elementwise::scalar_launch::<TA::Res, TA, TB>(self, c, lc, a, la, &b, &expr)
            }

            fn op_mutc_numa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: TA,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let tc = <TA::Res as CudaDType>::CNAME;
                let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "v")?;
                let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "t[it]")?;
                let expr = format!("(({x}) {} ({y}))", $opchar);
                elementwise::scalar_launch::<TA::Res, TB, TA>(self, c, lc, b, lb, &a, &expr)
            }
        }
    };
}

impl_ext_bitwise_cuda!(OpExtBitAndAPI, "&");
impl_ext_bitwise_cuda!(OpExtBitOrAPI, "|");
impl_ext_bitwise_cuda!(OpExtBitXorAPI, "^");

/// Array-API shift expression on `x` (value) and `y` (count) cast to the
/// promoted result C type `tc` of width `bits`; `shl` picks the
/// zero-out-of-range rule over the saturating one. The CPU ext rule —
/// negative, unrepresentable, or full-width left counts give 0, right
/// counts clamp at `bits - 1` — is decided *before* any C shift, so no
/// out-of-range count ever reaches the kernel. The left shift runs in the
/// unsigned twin of `tc` (signed-overflow shifts are C UB; the CPU ext
/// rule, like NumPy, wraps).
fn ext_shift_expr(tx: &str, ty: &str, tc: &str, x: &str, y: &str, bits: usize, shl: bool) -> Result<String> {
    let val = crate::kernels_ops::cast_expr_c(tx, tc, x)?;
    let cnt = crate::kernels_ops::cast_expr_c(ty, tc, y)?;
    let out_of_range = if is_signed_int_cname(tc) {
        format!("(({cnt}) < 0 || ({cnt}) >= {bits})")
    } else {
        format!("(({cnt}) >= {bits})")
    };
    if shl {
        let ut = unsigned_twin(tc);
        Ok(format!("({out_of_range} ? ({tc})0 : (({tc})((({ut})({val})) << ({cnt}))))"))
    } else {
        // clamp the count, then shift once: signed `>>` is arithmetic on
        // CUDA (the CPU/Rust semantics)
        Ok(format!("(({val}) >> ({out_of_range} ? ({tc}){lm1} : ({cnt})))", lm1 = bits - 1))
    }
}

/// The unsigned C type of the same width (signed left shifts go through
/// it to stay defined; unsigned types shift in themselves).
fn unsigned_twin(tc: &str) -> &'static str {
    match tc {
        "signed char" => "unsigned char",
        "short" => "unsigned short",
        "int" => "unsigned int",
        _ => "unsigned long long",
    }
}

/// Mixed-dtype array-API shifts (`rt::ext_shl`/`ext_shr`): semantics
/// mirror the CPU ext rows, not the masked ordinary shifts.
macro_rules! impl_ext_shift_cuda {
    ($OpAPI:ident, $shl:expr) => {
        impl<TA, TB, D> $OpAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
                + DeviceRawAPI<MaybeUninit<TA::Res>, Raw = CudaBuffer<MaybeUninit<TA::Res>>>,
            TA: CudaDType + DTypePromoteAPI<TB>,
            TB: CudaDType,
            TA::Res: CudaDType + CudaInt,
            D: DimAPI,
        {
            type TOut = TA::Res;

            fn op_mutc_refa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TA::Res>() * 8;
                let expr =
                    ext_shift_expr(TA::CNAME, TB::CNAME, <TA::Res as CudaDType>::CNAME, "a[ia]", "b[ib]", bits, $shl)?;
                elementwise::binary_launch::<TA::Res, TA, TB>(self, c, lc, a, la, b, lb, &expr)
            }

            fn op_mutc_refa_numb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
                b: TB,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TA::Res>() * 8;
                let expr =
                    ext_shift_expr(TA::CNAME, TB::CNAME, <TA::Res as CudaDType>::CNAME, "t[it]", "v", bits, $shl)?;
                elementwise::scalar_launch::<TA::Res, TA, TB>(self, c, lc, a, la, &b, &expr)
            }

            fn op_mutc_numa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<TA::Res>>,
                lc: &Layout<D>,
                a: TA,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TA::Res>() * 8;
                let expr =
                    ext_shift_expr(TA::CNAME, TB::CNAME, <TA::Res as CudaDType>::CNAME, "v", "t[it]", bits, $shl)?;
                elementwise::scalar_launch::<TA::Res, TB, TA>(self, c, lc, b, lb, &a, &expr)
            }
        }
    };
}

impl_ext_shift_cuda!(OpExtShlAPI, true);
impl_ext_shift_cuda!(OpExtShrAPI, false);

// /* #endregion */
// /* #region consuming remainder and shifts */
/// Left-consuming remainder (owned-left `a % b`, `a % x`): same device
/// signature as the compound assigns; `exprs::rem` carries the
/// zero-divisor and `MIN % -1` guards, the NumPy float sign-fix and the
/// Gaussian complex remainder.
macro_rules! impl_lconsume_rem_cuda {
    () => {
        impl<TA, TB, D> OpLConsumeRemAPI<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaArith,
            TB: CudaDType + CudaArith,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                a: &mut CudaBuffer<TA>,
                la: &Layout<D>,
                b: &CudaBuffer<TB>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "b[ib]")?;
                elementwise::binary_assign_launch::<TA, TB>(self, a, la, b, lb, &expr)
            }

            fn op_muta_numb(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>, b: TB) -> Result<()> {
                let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TA::CNAME, "t[it]", "v")?;
                elementwise::scalar_assign_launch::<TA, TB>(self, a, la, &b, &expr)
            }
        }
    };
}

impl_lconsume_rem_cuda!();

/// Right-consuming remainder (`x % owned_b`, scalar-left `x % a`): the
/// destination is the *second* operand, so the dividend is the source
/// expression and the divisor is the destination slot.
impl<TA, TB, D> OpRConsumeRemAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    D: DimAPI,
{
    fn op_muta_refb(&self, b: &mut CudaBuffer<TB>, lb: &Layout<D>, a: &CudaBuffer<TA>, la: &Layout<D>) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TB::CNAME, "b[ib]", "t[it]")?;
        elementwise::binary_assign_launch::<TB, TA>(self, b, lb, a, la, &expr)
    }

    fn op_muta_numb(&self, b: &mut CudaBuffer<TB>, lb: &Layout<D>, a: TA) -> Result<()> {
        let expr = crate::kernels::exprs::rem(TA::CNAME, TB::CNAME, TB::CNAME, "v", "t[it]")?;
        elementwise::scalar_assign_launch::<TB, TA>(self, b, lb, &a, &expr)
    }
}

/// Right-consuming left-shift expression: the value `x` (source type
/// `tx`) is cast to the destination type `tb` and shifted in its unsigned
/// twin (signed C `<<` is UB for negative values and `1 << 31`), while
/// the count `y` keeps its masked-to-width form.
fn rconsume_shl_expr(tx: &str, tb: &str, x: &str, y: &str, bits: usize) -> Result<String> {
    let val = crate::kernels_ops::cast_expr_c(tx, tb, x)?;
    let ut = unsigned_twin(tb);
    Ok(format!("(({tb})((({ut})({val})) << ({y} & {})))", bits - 1))
}

/// Right-consuming right-shift expression: the value is cast to the
/// destination type `tb` before shifting (a wider source would otherwise
/// shift in its own narrower width and hit C UB at destination-width
/// counts), keeping the arithmetic signed `>>` and the masked count.
fn rconsume_shr_expr(tx: &str, tb: &str, x: &str, y: &str, bits: usize) -> Result<String> {
    let val = crate::kernels_ops::cast_expr_c(tx, tb, x)?;
    Ok(format!("(({val}) >> ({y} & {}))", bits - 1))
}

/// Right-consuming shifts (`&a << owned_b`, `1 << a`): the mathematical
/// left operand supplies the value, the owned right operand is both
/// destination and count; the count is masked to the destination width
/// like the ordinary CUDA shifts (kept distinct from the ext rules). Both
/// shifts cast the value to the destination `TB` first so the source uses
/// the destination's width; the left shift then runs in
/// the unsigned twin (signed C `<<` is UB for negative values and
/// `1 << 31`), the right shift keeps the arithmetic `>>`.
macro_rules! impl_rconsume_shift_cuda {
    ($Trait:ident, $shl:expr) => {
        impl<TA, TB, D> $Trait<TA, TB, D> for DeviceCuda
        where
            Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>> + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
            TA: CudaDType + CudaInt,
            TB: CudaDType + CudaInt,
            D: DimAPI,
        {
            fn op_muta_refb(
                &self,
                b: &mut CudaBuffer<TB>,
                lb: &Layout<D>,
                a: &CudaBuffer<TA>,
                la: &Layout<D>,
            ) -> Result<()> {
                let bits = core::mem::size_of::<TB>() * 8;
                let expr = if $shl {
                    rconsume_shl_expr(TA::CNAME, TB::CNAME, "b[ib]", "t[it]", bits)?
                } else {
                    rconsume_shr_expr(TA::CNAME, TB::CNAME, "b[ib]", "t[it]", bits)?
                };
                elementwise::binary_assign_launch::<TB, TA>(self, b, lb, a, la, &expr)
            }

            fn op_muta_numb(&self, b: &mut CudaBuffer<TB>, lb: &Layout<D>, a: TA) -> Result<()> {
                let bits = core::mem::size_of::<TB>() * 8;
                let expr = if $shl {
                    rconsume_shl_expr(TA::CNAME, TB::CNAME, "v", "t[it]", bits)?
                } else {
                    rconsume_shr_expr(TA::CNAME, TB::CNAME, "v", "t[it]", bits)?
                };
                elementwise::scalar_assign_launch::<TB, TA>(self, b, lb, &a, &expr)
            }
        }
    };
}

impl_rconsume_shift_cuda!(OpRConsumeShlAPI, true);
impl_rconsume_shift_cuda!(OpRConsumeShrAPI, false);

// /* #endregion */
