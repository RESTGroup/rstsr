//! Elementwise device-op trait impls for `DeviceCuda`: arithmetic,
//! comparison, and unary float families. Element bounds live on these
//! device impls (`CudaDType` sub-traits), not on the tensor tier.

use crate::buffer::CudaBuffer;
use crate::dtype::{CudaArith, CudaCmp, CudaComplexFrom, CudaDType, CudaFloat, CudaReal, CudaTranscend};
use crate::kernels::elementwise;
use crate::prelude_dev::*;
use num::Zero;
use rstsr_dtype_traits::DTypeIntoFloatAPI;

// /* #region binary arithmetic */
#[duplicate_item(
    OpAPI   opchar;
    [OpAddAPI] ['+'];
    [OpSubAPI] ['-'];
    [OpMulAPI] ['*'];
    [OpDivAPI] ['/'];
)]
impl<TA, TB, TC, D> OpAPI<TA, TB, TC, D> for DeviceCuda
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
        let expr = crate::kernels::exprs::arith_bin(opchar, TA::CNAME, TB::CNAME, TC::CNAME, "a[ia]", "b[ib]");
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
        let expr = crate::kernels::exprs::arith_bin(opchar, TA::CNAME, TB::CNAME, TC::CNAME, "t[it]", "v");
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
        let expr = crate::kernels::exprs::arith_bin(opchar, TA::CNAME, TB::CNAME, TC::CNAME, "v", "t[it]");
        elementwise::scalar_launch::<TC, TB, TA>(self, c, lc, b, lb, &a, &expr)
    }
}

// /* #endregion */
// /* #region comparisons */
#[duplicate_item(
    OpAPI        opstr;
    [OpEqualAPI        ] ["=="];
    [OpNotEqualAPI     ] ["!="];
)]
impl<TA, TB, D> OpAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>,
    TA: CudaDType + crate::dtype::CudaEqCmp,
    TB: CudaDType + crate::dtype::CudaEqCmp,
    D: DimAPI,
{
    type TOut = bool;

    fn op_mutc_refa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<bool>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        elementwise::binary_launch::<bool, TA, TB>(self, c, lc, a, la, b, lb, &format!("(a[ia] {} b[ib])", opstr))
    }

    fn op_mutc_refa_numb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<bool>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: TB,
    ) -> Result<()> {
        elementwise::scalar_launch::<bool, TA, TB>(self, c, lc, a, la, &b, &format!("(t[it] {} v)", opstr))
    }

    fn op_mutc_numa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<bool>>,
        lc: &Layout<D>,
        a: TA,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        elementwise::scalar_launch::<bool, TB, TA>(self, c, lc, b, lb, &a, &format!("(v {} t[it])", opstr))
    }
}

#[duplicate_item(
    OpAPI        opstr;
    [OpGreaterAPI      ] [">" ];
    [OpGreaterEqualAPI ] [">="];
    [OpLessAPI         ] ["<" ];
    [OpLessEqualAPI    ] ["<="];
)]
impl<TA, TB, D> OpAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>,
    TA: CudaDType + CudaCmp,
    TB: CudaDType + CudaCmp,
    D: DimAPI,
{
    type TOut = bool;

    fn op_mutc_refa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<bool>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        elementwise::binary_launch::<bool, TA, TB>(self, c, lc, a, la, b, lb, &format!("(a[ia] {} b[ib])", opstr))
    }

    fn op_mutc_refa_numb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<bool>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: TB,
    ) -> Result<()> {
        elementwise::scalar_launch::<bool, TA, TB>(self, c, lc, a, la, &b, &format!("(t[it] {} v)", opstr))
    }

    fn op_mutc_numa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<bool>>,
        lc: &Layout<D>,
        a: TA,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        elementwise::scalar_launch::<bool, TB, TA>(self, c, lc, b, lb, &a, &format!("(v {} t[it])", opstr))
    }
}

// /* #endregion */
// /* #region transcendentals: real (libdevice) + complex (own header) */
/// Real transcendentals use CUDA libdevice (`sinf`/`sin`, ...); complex
/// ones use the rstsr_complex.cuh functions (Smith/Hull-Tenan formulas
/// as in CuPy complex.cuh and pytorch ComplexMath.cuh; see the header).
/// Bound is `CudaTranscend` (f32/f64/complex); integer inputs are rejected
/// at compile time, unlike the CPU devices which widen them to float. Binary
/// real special functions (`atan2`, `copysign`, `hypot`, `nextafter`) do
/// follow CPU promotion for integer and bool tensor operands.
#[duplicate_item(
    OpAPI        fn_base  is_recip  cfn        compose;
    [OpSinAPI     ] ["sin"]   [false] ["csin"]   [""];
    [OpCosAPI] ["cos"]         [false] ["ccos"]   [""];
    [OpTanAPI] ["tan"]         [false] ["ctan"]   [""];
    [OpAsinAPI] ["asin"]        [false] ["casin"]  [""];
    [OpAcosAPI] ["acos"]        [false] ["cacos"]  [""];
    [OpAtanAPI] ["atan"]        [false] ["catan"]  [""];
    [OpSinhAPI] ["sinh"]        [false] ["csinh"]  [""];
    [OpCoshAPI] ["cosh"]        [false] ["ccosh"]  [""];
    [OpTanhAPI] ["tanh"]        [false] ["ctanh"]  [""];
    [OpAsinhAPI] ["asinh"]       [false] ["casinh"] [""];
    [OpAcoshAPI] ["acosh"]       [false] ["cacosh"] [""];
    [OpAtanhAPI] ["atanh"]       [false] ["catanh"] [""];
    [OpExpAPI] ["exp"]         [false] ["cexp"]   [""];
    [OpExpm1API   ] ["expm1"]  [false] ["cexp"]   ["sub_one"];
    [OpLogAPI] ["log"]         [false] ["clog"]   [""];
    [OpLog1pAPI   ] ["log1p"]  [false] ["clog"]   ["add_one"];
    [OpLog2API    ] ["log2"]   [false] ["clog"]   ["div_ln2"];
    [OpLog10API   ] ["log10"]  [false] ["clog"]   ["div_ln10"];
    [OpSqrtAPI] ["sqrt"]        [false] ["csqrt"]  [""];
    [OpInvAPI     ] ["inv"]    [true]  ["" ]      [""];
    [OpReciprocalAPI] ["recip"] [true] ["" ]      [""];
)]
impl<T, D> OpAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + CudaTranscend,
    D: DimAPI,
{
    type TOut = T;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = transc_expr(T::CNAME, fn_base, cfn, compose, is_recip, "b[ib]")?;
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, &expr)
    }

    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
        let expr = transc_expr(T::CNAME, fn_base, cfn, compose, is_recip, "a[io]")?;
        // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
        let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// Element expression of one transcendental at C type `t`, operand `x`.
/// Real dtypes call libdevice (f-suffixed for float); complex calls the
/// header function, composing expm1/log1p/log2/log10 from cexp/clog
/// (CPU composes them the same way through num-complex).
fn transc_expr(t: &str, fn_base: &str, cfn: &str, compose: &str, is_recip: bool, x: &str) -> Result<String> {
    let s = crate::kernels::exprs::f(t);
    let complex = crate::dtype::is_complex_cname(t);
    // complex call names are template functions: one spelling for both
    // widths (overload resolution picks float/double real-math inside)
    if is_recip {
        return Ok(if complex {
            format!(
                "rstsr_cdiv(rstsr_make_complex(({})1.0, ({})0.0), {x})",
                crate::kernels::exprs::t_real(t),
                crate::kernels::exprs::t_real(t)
            )
        } else {
            format!("(1.0{s} / {x})")
        });
    }
    if compose.is_empty() {
        return Ok(if complex { format!("rstsr_{cfn}({x})") } else { format!("{fn_base}{s}({x})") });
    }
    if !complex {
        // real forms: libdevice provides the stable expm1/log1p and the
        // base-2/base-10 logarithms directly (no exp(x)-1 composition)
        return Ok(match compose {
            "sub_one" => format!("expm1{s}({x})"),
            "add_one" => format!("log1p{s}({x})"),
            "div_ln2" => format!("log2{s}({x})"),
            "div_ln10" => format!("log10{s}({x})"),
            other => rstsr_raise!(UnImplemented, "compose form {other} unknown")?,
        });
    }
    let r = crate::kernels::exprs::t_real(t);
    Ok(match compose {
        // cancellation-free forms mirrored from the CPU's ExtComplexFloat
        "sub_one" => format!("rstsr_cexpm1({x})"),
        "add_one" => format!("rstsr_clog1p({x})"),
        "div_ln2" => {
            let ln2 = format!("rstsr_make_complex(({})0.693147180559945309417232121458, ({})0.0)", r, r);
            format!("rstsr_cdiv(rstsr_clog({x}), {ln2})")
        },
        "div_ln10" => {
            let ln10 = format!("rstsr_make_complex(({})2.302585092994045684017991454684, ({})0.0)", r, r);
            format!("rstsr_cdiv(rstsr_clog({x}), {ln10})")
        },
        other => rstsr_raise!(UnImplemented, "compose form {other} unknown")?,
    })
}

// /* #endregion */
// /* #region promoting binaries */
/// The promoting-binary traits are `OpAPI<TA, TB, D>` with associated
/// `TOut`. `where`, `clip`, `pow`, `maximum`, `minimum`, `floor_divide`, and
/// the real special functions (`atan2`, `copysign`, `hypot`, `nextafter`)
/// promote mixed operands; `logaddexp` remains same-dtype. Float-only families
/// bound `CudaFloat`; real families bound `CudaReal`.
///
/// `f_suffix` aliases the exprs helper (real-math suffix by C type).
use crate::kernels::exprs::f as f_suffix;
use crate::kernels::exprs::{maximum as maximum_expr, minimum as minimum_expr};

/// Reject a negative scalar exponent for integer `pow` (CPU parity).
fn check_int_pow_exponent<T: CudaDType>(v: &T) -> Result<()> {
    // SAFETY: `CNAME` names the C representation of `T`, so the signed
    // integer views below match T's layout.
    let neg = unsafe {
        match T::CNAME {
            "signed char" => (*(v as *const T as *const i8)) < 0,
            "short" => (*(v as *const T as *const i16)) < 0,
            "int" => (*(v as *const T as *const i32)) < 0,
            "long long" => (*(v as *const T as *const i64)) < 0,
            _ => false,
        }
    };
    rstsr_assert!(!neg, InvalidValue, "integer power requires a non-negative exponent")?;
    Ok(())
}

/// Reject a negative element in an integer tensor exponent. The caller must
/// already have checked that the promoted output is integer; this is one
/// gathered D2H scan plus one sync, O(broadcast-exponent-numel).
fn check_int_pow_exponent_tensor<T: CudaDType, D: DimAPI>(
    device: &DeviceCuda,
    b: &CudaBuffer<T>,
    lb: &Layout<D>,
) -> Result<()> {
    if !crate::dtype::is_signed_int_cname(T::CNAME) {
        return Ok(());
    }
    let order = match device.default_order() {
        RowMajor => TensorIterOrder::C,
        ColMajor => TensorIterOrder::F,
    };
    let offsets: Vec<usize> = rstsr_common::layout::iterator::IterLayout::new(lb, order)?.collect();
    for v in crate::kernels_ops::gather_to_host(device, b, &offsets)? {
        check_int_pow_exponent(&v)?;
    }
    Ok(())
}

macro_rules! impl_promoting_binary {
    ($OpAPI:ident, $bound:ident, |$a:ident, $b:ident, $t:ident| $expr:expr) => {
        impl<T, D> $OpAPI<T, T, D> for DeviceCuda
        where
            Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
            T: CudaDType + $bound,
            D: DimAPI,
        {
            type TOut = T;

            fn op_mutc_refa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<T>>,
                lc: &Layout<D>,
                a: &CudaBuffer<T>,
                la: &Layout<D>,
                b: &CudaBuffer<T>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = {
                    let ($a, $b, $t) = ("a[ia]", "b[ib]", T::CNAME);
                    $expr.to_string()
                };
                elementwise::binary_launch::<T, T, T>(self, c, lc, a, la, b, lb, &expr)
            }

            fn op_mutc_refa_numb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<T>>,
                lc: &Layout<D>,
                a: &CudaBuffer<T>,
                la: &Layout<D>,
                b: T,
            ) -> Result<()> {
                let expr = {
                    let ($a, $b, $t) = ("t[it]", "v", T::CNAME);
                    $expr.to_string()
                };
                elementwise::scalar_launch::<T, T, T>(self, c, lc, a, la, &b, &expr)
            }

            fn op_mutc_numa_refb(
                &self,
                c: &mut CudaBuffer<MaybeUninit<T>>,
                lc: &Layout<D>,
                a: T,
                b: &CudaBuffer<T>,
                lb: &Layout<D>,
            ) -> Result<()> {
                let expr = {
                    let ($a, $b, $t) = ("v", "t[it]", T::CNAME);
                    $expr.to_string()
                };
                elementwise::scalar_launch::<T, T, T>(self, c, lc, b, lb, &a, &expr)
            }
        }
    };
}

/// Float output type of a promoting real special function.
type SpecialFloat<TA, TB> = <<TA as DTypePromoteAPI<TB>>::Res as DTypeIntoFloatAPI>::FloatType;

/// Cast both operands to the output float type and call the libdevice function at that width
/// (`hypot`/`hypotf` are the vendor functions; see the crate page for measured CPU/NumPy
/// last-ULP/overflow-threshold differences and the complex `abs`/`sign` contract). `copysign`
/// composes magnitude/sign bits directly: CUDA lowers the mixed-width libdevice call to arithmetic
/// `±|x|`, which preserves a NaN magnitude's original sign. The f64 half-word form is deliberate; a
/// 64-bit `&` mask folds back into that arithmetic.
fn special_float_expr(fn_base: &str, tc: &str, ta: &str, tb: &str, x: &str, y: &str) -> Result<String> {
    let x = crate::kernels_ops::cast_expr_c(ta, tc, x)?;
    let y = crate::kernels_ops::cast_expr_c(tb, tc, y)?;
    if fn_base == "copysign" {
        match tc {
            "float" => {
                return Ok(format!(
                    "__uint_as_float((__float_as_uint({x}) & 0x7fffffffu) | (__float_as_uint({y}) & 0x80000000u))"
                ));
            },
            "double" => {
                return Ok(format!(
                    "__hiloint2double((__double2hiint({x}) & 0x7fffffff) | (__double2hiint({y}) & (int)0x80000000u), __double2loint({x}))"
                ));
            },
            _ => {},
        }
    }
    Ok(format!("{fn_base}{}({x}, {y})", f_suffix(tc)))
}

/// Real special functions promote their operands left-first through
/// `DTypePromoteAPI`, cast each operand to the float type of the promoted
/// result, and evaluate the libdevice function at that width. Integer and bool
/// tensor operands widen to `f32`/`f64` as on the CPU devices; half/bf16,
/// complex, bool-only and `isize`/`usize` pairs remain compile-time exclusions,
/// and public scalar operands keep the tensor tier's `Num` bound.
#[duplicate_item(
    OpAPI           fn_base;
    [OpATan2API    ] ["atan2"];
    [OpCopySignAPI ] ["copysign"];
    [OpHypotAPI    ] ["hypot"];
    [OpNextAfterAPI] ["nextafter"];
)]
impl<TA, TB, D> OpAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<SpecialFloat<TA, TB>>, Raw = CudaBuffer<MaybeUninit<SpecialFloat<TA, TB>>>>,
    TA: CudaDType + DTypePromoteAPI<TB>,
    TB: CudaDType,
    TA::Res: DTypeIntoFloatAPI,
    SpecialFloat<TA, TB>: CudaFloat,
    D: DimAPI,
{
    type TOut = SpecialFloat<TA, TB>;

    fn op_mutc_refa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<SpecialFloat<TA, TB>>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let tc = <Self::TOut as CudaDType>::CNAME;
        let expr = special_float_expr(fn_base, tc, TA::CNAME, TB::CNAME, "a[ia]", "b[ib]")?;
        elementwise::binary_launch::<Self::TOut, TA, TB>(self, c, lc, a, la, b, lb, &expr)
    }

    fn op_mutc_refa_numb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<SpecialFloat<TA, TB>>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: TB,
    ) -> Result<()> {
        let tc = <Self::TOut as CudaDType>::CNAME;
        let expr = special_float_expr(fn_base, tc, TA::CNAME, TB::CNAME, "t[it]", "v")?;
        elementwise::scalar_launch::<Self::TOut, TA, TB>(self, c, lc, a, la, &b, &expr)
    }

    fn op_mutc_numa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<SpecialFloat<TA, TB>>>,
        lc: &Layout<D>,
        a: TA,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let tc = <Self::TOut as CudaDType>::CNAME;
        let expr = special_float_expr(fn_base, tc, TA::CNAME, TB::CNAME, "v", "t[it]")?;
        elementwise::scalar_launch::<Self::TOut, TB, TA>(self, c, lc, b, lb, &a, &expr)
    }
}

// CPU: (a.exp() + b.exp()).ln() — CUDA libdevice has no logaddexp; emit
// the same formula (fmax inside for stability is a numerical upgrade we
// do NOT take: CPU parity rules).
impl_promoting_binary!(OpLogAddExpAPI, CudaFloat, |a, b, t| format!(
    "log{s}((exp{s}({a}) + exp{s}({b})))",
    s = f_suffix(t)
));

/// `floor_divide` on operands already cast to the promoted output type.
/// Integer zero yields zero; signed MIN/-1 returns the dividend before any
/// signed division or remainder is evaluated.
fn floor_divide_expr(tc: &str, x: &str, y: &str) -> String {
    if tc == "float" || tc == "double" {
        let s = f_suffix(tc);
        format!("floor{s}(({x}) / ({y}))")
    } else if crate::dtype::is_signed_int_cname(tc) {
        let min = match tc {
            "signed char" => "(-128)",
            "short" => "(-32768)",
            "int" => "(-2147483647 - 1)",
            _ => "(-9223372036854775807LL - 1)",
        };
        format!(
            "(({y}) == 0 ? ({tc})0 : ((({x}) == {min} && ({y}) == -1) ? ({x}) : (({tc})(({x}) / ({y}))) - ({tc})((((({x}) % ({y})) != 0) && (((({x}) < 0) != (({y}) < 0)))) ? 1 : 0)))"
        )
    } else {
        format!(
            "(({y}) == 0 ? ({tc})0 : (({tc})(({x}) / ({y}))) - ({tc})((((({x}) % ({y})) != 0) && (((({x}) < 0) != (({y}) < 0)))) ? 1 : 0))"
        )
    }
}

#[duplicate_item(
    OpAPI expr;
    [OpFloorDivideAPI] [floor_divide_expr];
    [OpMaximumAPI] [maximum_expr];
    [OpMinimumAPI] [minimum_expr];
)]
impl<TA, TB, D> OpAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<TA::Res>, Raw = CudaBuffer<MaybeUninit<TA::Res>>>,
    TA: CudaDType + DTypePromoteAPI<TB>,
    TB: CudaDType,
    TA::Res: CudaReal,
    D: DimAPI,
{
    type TOut = TA::Res;

    fn op_mutc_refa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let tc = <TA::Res as CudaDType>::CNAME;
        let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "a[ia]")?;
        let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "b[ib]")?;
        let expr = expr(tc, &x, &y);
        elementwise::binary_launch::<TA::Res, TA, TB>(self, c, lc, a, la, b, lb, &expr)
    }

    fn op_mutc_refa_numb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: TB,
    ) -> Result<()> {
        let tc = <TA::Res as CudaDType>::CNAME;
        let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "t[it]")?;
        let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "v")?;
        let expr = expr(tc, &x, &y);
        elementwise::scalar_launch::<TA::Res, TA, TB>(self, c, lc, a, la, &b, &expr)
    }

    fn op_mutc_numa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        lc: &Layout<D>,
        a: TA,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let tc = <TA::Res as CudaDType>::CNAME;
        let x = crate::kernels_ops::cast_expr_c(TA::CNAME, tc, "v")?;
        let y = crate::kernels_ops::cast_expr_c(TB::CNAME, tc, "t[it]")?;
        let expr = expr(tc, &x, &y);
        elementwise::scalar_launch::<TA::Res, TB, TA>(self, c, lc, b, lb, &a, &expr)
    }
}

/// `pow`: both operands cast to the promoted output before evaluation.
/// Integer outputs wrap and truncate the exponent to u32; negative integer
/// exponents are rejected by a scalar check or one gathered scan + sync.
impl<TA, TB, D> OpPowAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<TA::Res>, Raw = CudaBuffer<MaybeUninit<TA::Res>>>,
    TA: CudaDType + DTypePromoteAPI<TB>,
    TB: CudaDType,
    TA::Res: CudaDType + CudaArith,
    D: DimAPI,
{
    type TOut = TA::Res;

    fn op_mutc_refa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        if lc.size() == 0 {
            return Ok(());
        }
        if crate::dtype::is_int_cname(Self::TOut::CNAME) && crate::dtype::is_signed_int_cname(TB::CNAME) {
            check_int_pow_exponent_tensor(self, b, lb)?;
        }
        let expr = crate::kernels::exprs::pow(TA::CNAME, TB::CNAME, Self::TOut::CNAME, "a[ia]", "b[ib]")?;
        elementwise::binary_launch(self, c, lc, a, la, b, lb, &expr)
    }

    fn op_mutc_refa_numb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: TB,
    ) -> Result<()> {
        if lc.size() == 0 {
            return Ok(());
        }
        if crate::dtype::is_int_cname(Self::TOut::CNAME) && crate::dtype::is_signed_int_cname(TB::CNAME) {
            check_int_pow_exponent(&b)?;
        }
        let expr = crate::kernels::exprs::pow(TA::CNAME, TB::CNAME, Self::TOut::CNAME, "t[it]", "v")?;
        elementwise::scalar_launch(self, c, lc, a, la, &b, &expr)
    }

    fn op_mutc_numa_refb(
        &self,
        c: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        lc: &Layout<D>,
        a: TA,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        if lc.size() == 0 {
            return Ok(());
        }
        if crate::dtype::is_int_cname(Self::TOut::CNAME) && crate::dtype::is_signed_int_cname(TB::CNAME) {
            check_int_pow_exponent_tensor(self, b, lb)?;
        }
        let expr = crate::kernels::exprs::pow(TA::CNAME, TB::CNAME, Self::TOut::CNAME, "v", "t[it]")?;
        elementwise::scalar_launch(self, c, lc, b, lb, &a, &expr)
    }
}

// /* #endregion */
// /* #region non-transcendental unaries (B5) */
// Floor/ceil/trunc/round: dtype-preserving (ints are identity on CPU);
// CUDA `floor/ceil/trunc/rint` match exactly. Same-type in/out.
macro_rules! impl_rounding_unary {
    ($OpAPI:ident, $fnbase:expr) => {
        impl<T, D> $OpAPI<T, D> for DeviceCuda
        where
            Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
            T: CudaDType + CudaReal,
            D: DimAPI,
        {
            type TOut = T;

            fn op_muta_refb(
                &self,
                a: &mut CudaBuffer<MaybeUninit<T>>,
                la: &Layout<D>,
                b: &CudaBuffer<T>,
                lb: &Layout<D>,
            ) -> Result<()> {
                // `CudaReal` excludes half; the float suffix is enough
                let expr = if T::CNAME == "float" {
                    format!("{}f(b[ib])", $fnbase)
                } else if T::CNAME == "double" {
                    format!("{}(b[ib])", $fnbase)
                } else {
                    // integer: identity (CPU ext_floor/ceil/trunc/round)
                    "b[ib]".to_string()
                };
                elementwise::unary_launch::<T, T>(self, a, la, b, lb, &expr)
            }

            fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
                let expr = if T::CNAME == "float" {
                    format!("{}f(a[io])", $fnbase)
                } else if T::CNAME == "double" {
                    format!("{}(a[io])", $fnbase)
                } else {
                    "a[io]".to_string()
                };
                // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
                let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
                elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
            }
        }
    };
}

impl_rounding_unary!(OpCeilAPI, "ceil");
impl_rounding_unary!(OpFloorAPI, "floor");
impl_rounding_unary!(OpTruncAPI, "trunc");

/// `round`: ties-to-even = CUDA `rint`, per component for complex (CPU
/// roundeven parity; `round_even` picks the form by C type).
impl<T, D> OpRoundAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + crate::dtype::CudaComplexFrom,
    D: DimAPI,
{
    type TOut = T;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::round_even(T::CNAME, "b[ib]");
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, &expr)
    }

    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
        let expr = crate::kernels::exprs::round_even(T::CNAME, "a[io]");
        // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
        let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// `abs`: same-type for reals (unsigned identity), magnitude for
/// complex (TOut = real part type). Complex is split out below.
impl<T, D> OpAbsAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<MaybeUninit<T::AbsOut>, Raw = CudaBuffer<MaybeUninit<T::AbsOut>>>,
    T: CudaDType + crate::dtype::CudaComplexFrom + ExtNum<AbsOut: CudaDType>,
    D: DimAPI,
{
    type TOut = T::AbsOut;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::abs(T::CNAME, T::AbsOut::CNAME, "b[ib]");
        elementwise::unary_launch::<T::AbsOut, T>(self, a, la, b, lb, &expr)
    }
    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>, la: &Layout<D>) -> Result<()> {
        if !<T as ExtNum>::ABS_SAME_TYPE {
            // complex/real-mismatch abs has no in-place form (CPU parity)
            rstsr_raise!(UnImplemented, "abs in-place requires a same-type dtype")?;
        }
        let expr = crate::kernels::exprs::abs(T::CNAME, T::AbsOut::CNAME, "a[io]");
        // SAFETY: T == T::AbsOut here (same-type abs)
        let a_typed: &mut CudaBuffer<T> =
            unsafe { &mut *(a as *mut CudaBuffer<MaybeUninit<T::AbsOut>> as *mut CudaBuffer<T>) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// `real`/`imag`: complex -> real part type; real dtypes -> identity
/// (T::AbsOut == T for reals).
impl<T, D> OpRealAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T::AbsOut>, Raw = CudaBuffer<MaybeUninit<T::AbsOut>>>,
    T: CudaDType + ExtNum<AbsOut: CudaDType>,
    D: DimAPI,
{
    type TOut = T::AbsOut;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr =
            if crate::dtype::is_complex_cname(T::CNAME) { "(b[ib]).re".to_string() } else { "b[ib]".to_string() };
        elementwise::unary_launch::<T::AbsOut, T>(self, a, la, b, lb, &expr)
    }
    fn op_muta(&self, _a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>, _la: &Layout<D>) -> Result<()> {
        if !<T as ExtNum>::ABS_SAME_TYPE {
            rstsr_raise!(UnImplemented, "real in-place requires a same-type dtype")?;
        }
        // real of a real dtype is the identity (no-op in place)
        Ok(())
    }
}

impl<T, D> OpImagAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T::AbsOut>, Raw = CudaBuffer<MaybeUninit<T::AbsOut>>>,
    T: CudaDType + ExtNum<AbsOut: CudaDType>,
    D: DimAPI,
{
    type TOut = T::AbsOut;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = if crate::dtype::is_complex_cname(T::CNAME) {
            "(b[ib]).im".to_string()
        } else {
            format!("({})0", T::AbsOut::CNAME)
        };
        elementwise::unary_launch::<T::AbsOut, T>(self, a, la, b, lb, &expr)
    }
    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T::AbsOut>>, la: &Layout<D>) -> Result<()> {
        if !<T as ExtNum>::ABS_SAME_TYPE {
            rstsr_raise!(UnImplemented, "imag in-place requires a same-type dtype")?;
        }
        // imag of a real dtype is 0: fill in place
        let expr = format!("({})0", T::AbsOut::CNAME);
        let a_typed: &mut CudaBuffer<T> =
            unsafe { &mut *(a as *mut CudaBuffer<MaybeUninit<T::AbsOut>> as *mut CudaBuffer<T>) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// `conj`: complex -> conjugate; real -> identity (CPU conj on real is
/// identity through ExtNum::ext_conj default).
impl<T, D> OpConjAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + CudaComplexFrom,
    D: DimAPI,
{
    type TOut = T;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = if crate::dtype::is_complex_cname(T::CNAME) {
            "rstsr_cconj(b[ib])".to_string()
        } else {
            "b[ib]".to_string()
        };
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, &expr)
    }
    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
        let expr = if crate::dtype::is_complex_cname(T::CNAME) {
            "rstsr_cconj(a[io])".to_string()
        } else {
            "a[io]".to_string()
        };
        // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
        let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// `sign`: -1/0/1 (NaN->NaN floats); complex follows CPU `ExtNum::ext_sign` (componentwise
/// `z/|z|`, zero magnitude -> `+0`; magnitude follows the vendor `hypot`).
impl<T, D> OpSignAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + crate::dtype::CudaComplexFrom,
    D: DimAPI,
{
    type TOut = T;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::sign(T::CNAME, "b[ib]");
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, &expr)
    }
    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
        let expr = crate::kernels::exprs::sign(T::CNAME, "a[io]");
        // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
        let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// `square`: x*x, any CudaArith dtype (CPU bound Mul<Output=T>).
impl<T, D> OpSquareAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + CudaArith,
    D: DimAPI,
{
    type TOut = T;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, "(b[ib] * b[ib])")
    }
    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
        // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
        let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, "(a[io] * a[io])")
    }
}

/// `ext_neg`: two's-complement wrap for unsigned, plain negate else. The
/// signed-integer minimum is handled by the shared `exprs::neg` builder
/// (C unary minus is UB there).
impl<T, D> OpExtNegAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + CudaArith,
    D: DimAPI,
{
    type TOut = T;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::neg(T::CNAME, "b[ib]");
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, &expr)
    }

    fn op_muta(&self, a: &mut CudaBuffer<MaybeUninit<T>>, la: &Layout<D>) -> Result<()> {
        let expr = crate::kernels::exprs::neg(T::CNAME, "a[io]");
        // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
        let a_typed: &mut CudaBuffer<T> = unsafe { crate::assignment::transmute_mut(a) };
        elementwise::unary_launch_inplace::<T>(self, a_typed, la, &expr)
    }
}

/// Arithmetic negation (`-a`, `rt::neg`, `.neg()`): the CPU bound
/// (`Neg<Output = TA>` on both operands) excludes unsigned and bool, so
/// the kernel serves signed integers, floats and complex only.
impl<TA, TB, D> OpNegAPI<TA, TB, D> for DeviceCuda
where
    Self: DeviceRawAPI<MaybeUninit<TA>, Raw = CudaBuffer<MaybeUninit<TA>>>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
    TA: CudaDType + core::ops::Neg<Output = TA>,
    TB: CudaDType + core::ops::Neg<Output = TA>,
    D: DimAPI,
{
    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<TA>>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::neg(TA::CNAME, "b[ib]");
        elementwise::unary_launch::<TA, TB>(self, a, la, b, lb, &expr)
    }

    fn op_muta(&self, a: &mut CudaBuffer<TA>, la: &Layout<D>) -> Result<()> {
        let expr = crate::kernels::exprs::neg(TA::CNAME, "a[io]");
        elementwise::unary_launch_inplace::<TA>(self, a, la, &expr)
    }
}

/// `not` (logical_not / bitwise invert): bool -> `!`, ints -> `~`
/// (CPU bound: `!` applies to bool and integers; same-type in/out).
impl<T, D> OpNotAPI<T, T, D> for DeviceCuda
where
    Self: DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>> + DeviceRawAPI<T, Raw = CudaBuffer<T>>,
    T: CudaDType + crate::dtype::CudaBitwise,
    D: DimAPI,
{
    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = if T::CNAME == "bool" { "(!b[ib])" } else { "(~b[ib])" };
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, expr)
    }

    fn op_muta(&self, a: &mut CudaBuffer<T>, la: &Layout<D>) -> Result<()> {
        let expr = if T::CNAME == "bool" { "(!a[io])" } else { "(~a[io])" };
        elementwise::unary_launch_inplace::<T>(self, a, la, expr)
    }
}

/// boolean-output queries: is_nan/is_inf/is_finite (floats+complex on
/// CPU); generated per-component for complex (true if any component NaN).
macro_rules! impl_query_unary {
    ($OpAPI:ident, $real:expr, $c32:expr, $c64:expr) => {
        impl<T, D> $OpAPI<T, D> for DeviceCuda
        where
            Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
                + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>,
            T: CudaDType + crate::dtype::CudaQuery,
            D: DimAPI,
        {
            type TOut = bool;

            fn op_muta_refb(
                &self,
                a: &mut CudaBuffer<MaybeUninit<bool>>,
                la: &Layout<D>,
                b: &CudaBuffer<T>,
                lb: &Layout<D>,
            ) -> Result<()> {
                // NVRTC defines the unsuffixed overloads only; float and
                // half promote implicitly (there is no `isnanf`/`isinff`)
                let expr = match T::CNAME {
                    "float" | "double" => format!("{}(b[ib])", $real),
                    "__half" => format!("{}(__half2float(b[ib]))", $real),
                    "__nv_bfloat16" => format!("{}(__bfloat162float(b[ib]))", $real),
                    "rstsr_c32" => $c32.to_string(),
                    "rstsr_c64" => $c64.to_string(),
                    other => rstsr_raise!(UnImplemented, "query unary dtype {other} not covered")?,
                };
                elementwise::unary_launch::<bool, T>(self, a, la, b, lb, &expr)
            }

            fn op_muta(&self, _a: &mut CudaBuffer<MaybeUninit<bool>>, _la: &Layout<D>) -> Result<()> {
                // bool output has no in-place form (CPU: unreachable!())
                rstsr_raise!(UnImplemented, "query unaries have no in-place form")?
            }
        }
    };
}

impl_query_unary!(OpIsNanAPI, "isnan", "(isnan(b[ib].re) || isnan(b[ib].im))", "(isnan(b[ib].re) || isnan(b[ib].im))");
impl_query_unary!(OpIsInfAPI, "isinf", "(isinf(b[ib].re) || isinf(b[ib].im))", "(isinf(b[ib].re) || isinf(b[ib].im))");
impl_query_unary!(
    OpIsFiniteAPI,
    "isfinite",
    "(isfinite(b[ib].re) && isfinite(b[ib].im))",
    "(isfinite(b[ib].re) && isfinite(b[ib].im))"
);

/// `signbit`: bool out; real dtypes (CPU bound ExtReal).
impl<T, D> OpSignBitAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>,
    T: CudaDType + crate::dtype::CudaReal,
    D: DimAPI,
{
    type TOut = bool;

    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<bool>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        let expr = crate::kernels::exprs::signbit(T::CNAME, "b[ib]");
        elementwise::unary_launch::<bool, T>(self, a, la, b, lb, &expr)
    }
    fn op_muta(&self, _a: &mut CudaBuffer<MaybeUninit<bool>>, _la: &Layout<D>) -> Result<()> {
        // bool output has no in-place form (CPU: unreachable!())
        rstsr_raise!(UnImplemented, "signbit has no in-place form")?
    }
}

/// `positive`: identity copy (CPU: clone per element).
impl<T, D> OpPositiveAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType,
    D: DimAPI,
{
    fn op_muta_refb(
        &self,
        a: &mut CudaBuffer<MaybeUninit<T>>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
    ) -> Result<()> {
        elementwise::unary_launch::<T, T>(self, a, la, b, lb, "b[ib]")
    }
}

use crate::kernels::reduce;
use crate::kernels::reduce_plan::classify_vecdot;

impl<T, D> DeviceVecdotAPI<T, T, T, D, D, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>,
    T: CudaDType + ExtNum + Zero,
    D: DimAPI,
{
    fn vecdot(
        &self,
        c: &mut CudaBuffer<MaybeUninit<T>>,
        lc: &Layout<D>,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        b: &CudaBuffer<T>,
        lb: &Layout<D>,
        axes_a: &[isize],
        axes_b: &[isize],
    ) -> Result<()> {
        // The trait takes no `order`: each device supplies its own default. This is the same value
        // the CPU path receives from its caller.
        let order: FlagOrder = self.default_order();

        // Work on dynamic layouts: the split destroys static rank knowledge, and the classifier
        // must see exactly the `Layout<IxD>` the CPU code sees so the port stays faithful.
        let la_d = la.to_dim::<IxD>()?;
        let lb_d = lb.to_dim::<IxD>()?;
        let lc_d = lc.to_dim::<IxD>()?;

        let tuning = self.ordinal_obj().device_tuning();
        let plan = classify_vecdot(&la_d, &lb_d, &lc_d, axes_a, axes_b, core::mem::size_of::<T>(), order, tuning)?;

        // The plan already carries the strides, so the launcher needs the split layouts only for
        // their base offsets. No broadcast-alignment here: the classifier aligns its own copy and
        // the output's offset does not move under it.
        let (las, _) = la_d.dim_split_axes(axes_a)?;
        let (lbs, _) = lb_d.dim_split_axes(axes_b)?;

        reduce::vecdot_launch(self, c, &lc_d, a, &las, b, &lbs, &plan)
    }
}

// /* #endregion */
#[cfg(test)]
mod tests {
    use super::floor_divide_expr;

    #[test]
    fn signed_floor_divide_guard_precedes_division_and_remainder() {
        for (tc, min) in [
            ("signed char", "(-128)"),
            ("short", "(-32768)"),
            ("int", "(-2147483647 - 1)"),
            ("long long", "(-9223372036854775807LL - 1)"),
        ] {
            let expr = floor_divide_expr(tc, "x", "y");
            let expected = format!(
                "((y) == 0 ? ({tc})0 : (((x) == {min} && (y) == -1) ? (x) : (({tc})((x) / (y))) - ({tc})(((((x) % (y)) != 0) && ((((x) < 0) != ((y) < 0)))) ? 1 : 0)))"
            );
            assert_eq!(expr, expected, "{tc}");
        }
    }

    #[test]
    fn floor_divide_dispatch_uses_promoted_type() {
        assert_eq!(floor_divide_expr("float", "x", "y"), "floorf((x) / (y))");
        assert_eq!(floor_divide_expr("double", "x", "y"), "floor((x) / (y))");
        let unsigned = floor_divide_expr("unsigned long long", "x", "y");
        assert!(!unsigned.contains("== -1"), "{unsigned}");
        assert!(unsigned.find("((y) == 0").expect("zero guard") < unsigned.find("((x) / (y))").expect("division"));
    }
}
