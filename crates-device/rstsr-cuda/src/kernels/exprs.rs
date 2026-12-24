//! CUDA C element-expression builders for the op families that need
//! dtype-class dispatch beyond a plain infix operator.
//!
//! Semantics mirror the CPU devices' bound tables (`ExtReal` /
//! `ExtNum` / `ExtComplexFloat` in rstsr-dtype-traits): float
//! min/max propagate NaN, float remainder is the IEEE fmod-class with
//! NumPy sign fixing, complex rem is the Gaussian-integer remainder.
//! CUDA-native functions are used where CPU and CUDA semantics
//! coincide (`fmax/fmin` + explicit NaN guards, `rint`, `trunc`, ...).

use crate::backend::BACKEND;
use crate::dtype::{is_complex_cname, is_half_cname, is_int_cname, is_signed_int_cname, is_unsigned_cname};
use crate::kernels_ops::cast_expr_c;

/// The compute-type C name an operand computes in (half promotes to
/// float, complex stays complex, everything else is itself).
pub(crate) fn compute_type(cname: &str) -> String {
    match cname {
        "__half" | "__nv_bfloat16" => "float".to_string(),
        _ => cname.to_string(),
    }
}

/// Load expression of operand `x` of C type `t` into its compute type.
pub(crate) fn load(t: &str, x: &str) -> String {
    match t {
        "__half" => format!("__half2float({x})"),
        "__nv_bfloat16" => format!("__bfloat162float({x})"),
        _ => x.to_string(),
    }
}

/// Nonzero predicate for the unary count fold. Half loads through float;
/// complex tests each component so tiny values and NaNs are not squared away.
pub(crate) fn nonzero(t: &str, x: &str) -> String {
    if is_complex_cname(t) {
        format!("((({x}).re != 0.0) || (({x}).im != 0.0))")
    } else if is_half_cname(t) {
        format!("(({}) != 0.0f)", load(t, x))
    } else {
        format!("(({x}) != ({t})0)")
    }
}

/// Store expression of compute-type value `x` into C type `t`.
pub(crate) fn store(t: &str, x: &str) -> String {
    match t {
        "__half" => format!("__float2half({x})"),
        "__nv_bfloat16" => format!("__float2bfloat16({x})"),
        _ => x.to_string(),
    }
}

/// The real-math function suffix of a compute type (`f` for float).
pub(crate) fn f(compute: &str) -> &'static str {
    if compute == "float" {
        "f"
    } else {
        ""
    }
}

/* #region remainder */

/// Whether a C type name is a floating-point type (half included).
fn is_float_cname(t: &str) -> bool {
    matches!(t, "float" | "double") || is_half_cname(t)
}

/// Widen or cast an operand expression to the complex C type `tc` (mixed complex widths go through
/// the component cast in [`cast_expr_c`]).
fn to_complex(tc: &str, t: &str, x: &str) -> Result<String> {
    cast_expr_c(t, tc, x)
}

/// `rem` element expression on operands `x` (dividend) and `y` (divisor)
/// of C types `tx`/`ty`, output type `tc`.
///
/// Refused with `InvalidValue` (before any launch or allocation):
/// - a complex operand with a non-complex output (complex-to-real);
/// - mixed integer/float operands, for every output type.
///
/// Supported routes:
/// - complex output (any operand complex): Gaussian-integer remainder (num-complex `Rem`), complex
///   operands of mixed widths cast componentwise, and the real side widened to complex;
/// - ints: dividend-sign `%` with zero and signed `MIN % -1` mapped to 0 (a plain `%` traps/UBs);
/// - floats: CPU `ExtReal::ext_rem` = fmod then sign-fix toward the divisor (`rstsr_frem` device
///   helper below);
/// - half: round-trips through f32 (CPU does the same).
pub(crate) fn rem(tx: &str, ty: &str, tc: &str, x: &str, y: &str) -> Result<String> {
    let backend = crate::backend::BACKEND_LOWER;
    if (is_complex_cname(tx) || is_complex_cname(ty)) && !is_complex_cname(tc) {
        return rstsr_raise!(
            InvalidValue,
            "{backend} rem: no kernel for {tx} % {ty} -> {tc} (complex-to-real cast has no kernel)"
        );
    }
    if (is_int_cname(tx) && is_float_cname(ty)) || (is_float_cname(tx) && is_int_cname(ty)) {
        return rstsr_raise!(
            InvalidValue,
            "{backend} rem: no kernel for {tx} % {ty} -> {tc} (mixed integer/float operands have no kernel)"
        );
    }
    if is_complex_cname(tc) {
        return Ok(format!("rstsr_crem({}, {})", to_complex(tc, tx, x)?, to_complex(tc, ty, y)?));
    }
    if is_half_cname(tx) || is_half_cname(ty) {
        let (lx, ly) = (load(tx, x), load(ty, y));
        return Ok(store(tc, &format!("rstsr_fremf({lx}, {ly})")));
    }
    if is_int_cname(tx) || is_int_cname(ty) {
        // `MIN % -1` is UB in C; the result is 0 for every signed pair, so
        // fold it into the zero arm (both sides must be signed: `-1` is
        // only a true negative one, and the common type a signed one,
        // in that case)
        let sign_guard =
            if is_signed_int_cname(tx) && is_signed_int_cname(ty) { format!(" || ({y}) == -1") } else { String::new() };
        return Ok(format!("(({y} == 0{sign_guard}) ? ({tc})0 : ({tc})(({x}) % ({y})))"));
    }
    let s = f(&compute_type(tc));
    Ok(format!("rstsr_frem{s}({x}, {y})"))
}

/// Negation expression: complex routes through the C++ unary operator (the
/// `rstsr_cneg` helper); half computes through float; signed integers are
/// defined at the type minimum (C unary minus is UB there; the CPU
/// devices wrap in release); unsigned and float negate directly
/// (mod-2^N / IEEE).
pub(crate) fn neg(tc: &str, x: &str) -> String {
    if is_complex_cname(tc) {
        return format!("(-{x})");
    }
    if is_half_cname(tc) {
        return store(tc, &format!("-{}", load(tc, x)));
    }
    if is_signed_int_cname(tc) {
        let min = match tc {
            "signed char" => "(-128)",
            "short" => "(-32768)",
            "int" => "(-2147483647 - 1)",
            _ => "(-9223372036854775807LL - 1)",
        };
        return format!("({x} == {min} ? {x} : (-{x}))");
    }
    format!("(-{x})")
}

/// Whether DTK hipRTC needs the wide division helper.
fn use_dtk_div_promote() -> bool {
    #[cfg(rstsr_hip)]
    {
        crate::hiprc::ABI_FAMILY == "dtk"
    }
    #[cfg(not(rstsr_hip))]
    {
        false
    }
}

/// Binary arithmetic expression for `x op y` computed from `tx`/`ty` and stored as `tc`.
///
/// Integer division by zero yields 0 (NumPy; the CPU reference device panics
/// on Rust's `/`). Signed division guards the computation-width minimum before
/// `MIN / -1`; the minimum arm converts the dividend to the output type.
/// Signed-char/short minimum arms apply only when both operands and the output
/// are that same type; wider outputs use C integer promotion.
/// Direct mixed-output signed narrowing remains C++17 implementation-defined;
/// unsigned destinations use modulo and float destinations use floating conversion rules.
pub(crate) fn arith_bin(op: char, tx: &str, ty: &str, tc: &str, x: &str, y: &str) -> String {
    if op == '/' && is_int_cname(tx) && is_int_cname(ty) {
        // C promotes small integer operands to int. Spell the promotion out so
        // hipRTC cannot narrow the division before the wider result cast.
        let small_int = |t: &str| matches!(t, "signed char" | "unsigned char" | "short" | "unsigned short");
        let (x_div, y_div) = if small_int(tx) && small_int(ty) {
            (format!("((int)({x}))"), format!("((int)({y}))"))
        } else {
            (format!("({x})"), format!("({y})"))
        };
        let div_inner = if small_int(tx) && small_int(ty) && use_dtk_div_promote() {
            format!("rstsr_div_promote({x}, {y})")
        } else {
            format!("{x_div} / {y_div}")
        };
        if tc != "float" && tc != "double" && !is_int_cname(tc) {
            return format!("({div_inner})");
        }
        let min = if is_signed_int_cname(tx) && is_signed_int_cname(ty) {
            if tx == "long long" || ty == "long long" {
                Some("(-9223372036854775807LL - 1)")
            } else if tx == "int" || ty == "int" {
                Some("(-2147483647 - 1)")
            } else if tx == ty && tc == tx && tx == "signed char" {
                Some("(-128)")
            } else if tx == ty && tc == tx && tx == "short" {
                Some("(-32768)")
            } else {
                None
            }
        } else {
            None
        };
        if let Some(min) = min {
            return format!(
                "(({y}) == 0 ? ({tc})0 : ((({x}) == {min} && ({y}) == -1) ? (({tc})({x})) : (({tc})({div_inner}))))"
            );
        }
        return format!("(({y}) == 0 ? ({tc})0 : (({tc})({div_inner})))");
    }
    if op == '/' && is_int_cname(tc) {
        return format!("(({y}) == 0 ? ({tc})0 : (({tc})(({x}) / ({y}))))");
    }
    format!("(({x}) {op} ({y}))")
}

/// `pow` element expression in the promoted output type. Integer output
/// uses shift-square `rstsr_ipow` (CPU `ext_pow`); float and complex output
/// use `powf`/`pow` and `rstsr_cpow`. Half output is not admitted by the op.
pub(crate) fn pow(tx: &str, ty: &str, tc: &str, x: &str, y: &str) -> Result<String> {
    let x = cast_expr_c(tx, tc, x)?;
    let y = cast_expr_c(ty, tc, y)?;
    if is_complex_cname(tc) {
        return Ok(format!("rstsr_cpow({x}, {y})"));
    }
    if is_int_cname(tc) {
        return Ok(format!("rstsr_ipow({x}, {y})"));
    }
    Ok(format!("pow{}({x}, {y})", f(tc)))
}

/* #endregion */

/* #region min/max */

/// `maximum` element expression (CPU `ExtReal::ext_max`: NaN propagates
/// for floats; ints compare directly; half compares through float).
pub(crate) fn maximum(tc: &str, x: &str, y: &str) -> String {
    if is_complex_cname(tc) {
        // declined at the tensor layer (as on CPU); unreachable guard
        return format!("({x})");
    }
    if is_half_cname(tc) {
        let (lx, ly) = (load(tc, x), load(tc, y));
        return store(
            tc,
            &format!("(__hisnan({lx}) ? ({lx}) : (__hisnan({ly}) ? ({ly}) : ({lx} > {ly} ? ({lx}) : ({ly}))))"),
        );
    }
    if tc == "float" || tc == "double" {
        return nan_max_min(tc, x, y, true);
    }
    format!("(({x}) > ({y}) ? ({x}) : ({y}))")
}

/// `minimum` element expression (see [`maximum`]).
pub(crate) fn minimum(tc: &str, x: &str, y: &str) -> String {
    if is_complex_cname(tc) {
        return format!("({x})");
    }
    if is_half_cname(tc) {
        let (lx, ly) = (load(tc, x), load(tc, y));
        return store(
            tc,
            &format!("(__hisnan({lx}) ? ({lx}) : (__hisnan({ly}) ? ({ly}) : ({lx} < {ly} ? ({lx}) : ({ly}))))"),
        );
    }
    if tc == "float" || tc == "double" {
        return nan_max_min(tc, x, y, false);
    }
    format!("(({x}) < ({y}) ? ({x}) : ({y}))")
}

/// NaN-propagating fmax/fmin pair (the CPU float semantics); `max`
/// selects the direction. Callers admit float/double only.
fn nan_max_min(tc: &str, x: &str, y: &str, max: bool) -> String {
    let op = match (tc, max) {
        ("double", true) => "rstsr_maxnand",
        ("double", false) => "rstsr_minnand",
        ("float", true) => "rstsr_maxnanf",
        ("float", false) => "rstsr_minnanf",
        _ => unreachable!("nan_max_min is float-only"),
    };
    format!("{op}({x}, {y})")
}

/* #endregion */

/* #region unary float-class helpers */

/// `round` = ties-to-even: CUDA `rint` (f32/f64; half via float; integers
/// are the identity, as on the CPU).
pub(crate) fn round_even(tc: &str, x: &str) -> String {
    if is_complex_cname(tc) {
        let r = t_real(tc);
        return format!(
            "rstsr_make_complex(rint{rs}(({x}).re), rint{rs}(({x}).im))",
            rs = if r == "float" { "f" } else { "" },
        );
    }
    if is_half_cname(tc) {
        return store(tc, &format!("rintf({})", load(tc, x)));
    }
    if is_int_cname(tc) {
        return x.to_string();
    }
    format!("rint{}({})", f(tc), x)
}

/// `sign` (CPU `ExtNum::ext_sign`): NaN->NaN, ±1, 0->0; complex is componentwise
/// z/|z| with zero magnitude -> +0 (the rstsr_csign helper in the complex header).
pub(crate) fn sign(tc: &str, x: &str) -> String {
    if is_complex_cname(tc) {
        return format!("rstsr_csign({x})");
    }
    if is_half_cname(tc) {
        let lx = load(tc, x);
        return store(tc, &format!("(isnan({lx}) ? ({lx}) : (({lx}) > 0.0f ? 1.0f : (({lx}) < 0.0f ? -1.0f : 0.0f)))"));
    }
    if tc == "float" || tc == "double" {
        // `isnan` is overloaded for float and double in NVRTC; the
        // f-suffixed spelling does not exist
        return format!("(isnan({x}) ? ({x}) : (({x}) > 0 ? ({tc})1 : (({x}) < 0 ? ({tc})-1 : ({tc})0)))");
    }
    // integers: CPU ext_sign for ints is -1/0/1 by comparison
    format!("((({x}) > 0) - (({x}) < 0))")
}

/// `signbit` element expression into bool (integers compare against zero;
/// unsigned is always false, as on the CPU `ExtReal`).
pub(crate) fn signbit(tc: &str, x: &str) -> String {
    if is_complex_cname(tc) {
        // declined on CPU (signbit of complex is not ExtReal); unreachable
        return "false".to_string();
    }
    if is_half_cname(tc) {
        // sign bit test through float conversion preserves -0.0
        return format!("(signbit({}))", load(tc, x));
    }
    if is_unsigned_cname(tc) {
        return "false".to_string();
    }
    if is_int_cname(tc) {
        return format!("((({x}) < 0))");
    }
    format!("(signbit({}))", x)
}

/// The real component C type of a (possibly complex) C type name.
pub(crate) fn t_real(t: &str) -> &'static str {
    if t == "rstsr_c32" {
        "float"
    } else {
        "double"
    }
}

/// `abs` into the output C type `tout` (complex -> magnitude (real),
/// half -> half, ints/floats -> same-type abs).
pub(crate) fn abs(tx: &str, tout: &str, x: &str) -> String {
    if is_complex_cname(tx) {
        let v = format!("rstsr_cabs({x})");
        // c32 -> f32 / c64 -> f64: no further cast needed when tout matches
        if (tx == "rstsr_c32" && tout == "float") || (tx == "rstsr_c64" && tout == "double") {
            return v;
        }
        return format!("(({tout})({v}))");
    }
    if is_half_cname(tx) {
        let lx = load(tx, x);
        return store(tx, &format!("fabsf({lx})"));
    }
    if tx.contains("unsigned") {
        // unsigned abs is identity on CPU
        return format!("({x})");
    }
    match tx {
        // NVRTC has no `absf`; float abs is `fabsf`
        "float" => format!("fabsf({x})"),
        "double" => format!("fabs({x})"),
        // `abs` is defined for every CUDA integer width
        _ => format!("abs({x})"),
    }
}

/* #endregion */

/* #region isclose */

use crate::prelude_dev::*;

/// NaN test on a raw operand, or `None` when the type has no NaN.
fn isclose_nan_test(t: &str, x: &str) -> Option<String> {
    match t {
        "float" | "double" => Some(format!("isnan({x})")),
        "__half" => Some(format!("isnan(__half2float({x}))")),
        "__nv_bfloat16" => Some(format!("isnan(__bfloat162float({x}))")),
        "rstsr_c32" | "rstsr_c64" => Some(format!("(isnan(({x}).re) || isnan(({x}).im))")),
        _ => None,
    }
}

/// `isclose` comparison `(diff <= atol + rtol * absb)` on operands `x`/`y`
/// of C types `ta`/`tb`, promoted to `tp`, compared in the tolerance type
/// `te`. Mirrors `rstsr_dtype_traits::isclose`: the pair is promoted, the
/// difference is `ext_abs_diff` in the promoted type, and both sides are
/// cast to `te` before the comparison. Integer differences take the CPU
/// `ext_abs_diff` form (larger minus smaller in the promoted width).
pub(crate) fn isclose_expr(
    ta: &str,
    tb: &str,
    tp: &str,
    te: &str,
    x: &str,
    y: &str,
    rtol: &str,
    atol: &str,
) -> Result<String> {
    if is_half_cname(te) {
        return Err(rstsr_error!(UnImplemented, "half tolerance type is not supported for {BACKEND} isclose"));
    }
    // operand load target: complex stays complex (the difference is taken
    // in the complex type, then `rstsr_cabs`); half loads into float
    let load_t = if is_complex_cname(tp) {
        tp
    } else if is_half_cname(tp) {
        "float"
    } else {
        tp
    };
    let pa = cast_expr_c(ta, load_t, x)?;
    let pb = cast_expr_c(tb, load_t, y)?;
    // `cd_t` is the type the difference/absb live in before the `te` cast
    let (diff, absb, cd_t) = if is_complex_cname(tp) {
        // CPU ext_abs/ext_abs_diff of complex: the magnitude (real type)
        (format!("rstsr_cabs(({pa}) - ({pb}))"), abs(tp, t_real(tp), &pb), t_real(tp).to_string())
    } else if is_int_cname(tp) {
        // larger minus smaller: no negative diff (signed) and no wrap (unsigned)
        (
            format!("((({pa}) >= ({pb})) ? (({tp})(({pa}) - ({pb}))) : (({tp})(({pb}) - ({pa}))))"),
            format!("(({tp})((({pb}) > ({tp})0) ? ({pb}) : (({tp})0 - ({pb}))))"),
            tp.to_string(),
        )
    } else if tp == "bool" {
        (format!("((bool)(({pa}) - ({pb})))"), format!("({pb})"), "bool".to_string())
    } else {
        // float/half: IEEE |a-b| equals the CPU's branch-form
        // ext_abs_diff for every input incl. NaN
        (abs(load_t, load_t, &format!("({pa}) - ({pb})")), abs(load_t, load_t, &pb), load_t.to_string())
    };
    let cd = if cd_t == te { diff } else { cast_expr_c(&cd_t, te, &diff)? };
    let cb = if cd_t == te { absb } else { cast_expr_c(&cd_t, te, &absb)? };
    Ok(format!("({cd} <= ({atol}) + ({rtol}) * {cb})"))
}

/// Equal-NaN arm of `isclose` on the raw operands; `"0"` when either side
/// has no NaN representation (promotion preserves NaN-ness, so testing the
/// raw operands matches the CPU's promoted check).
pub(crate) fn isclose_nan_expr(ta: &str, x: &str, tb: &str, y: &str) -> Result<String> {
    match (isclose_nan_test(ta, x), isclose_nan_test(tb, y)) {
        (Some(a), Some(b)) => Ok(format!("(({a}) && ({b}))")),
        _ => Ok("0".to_string()),
    }
}

/// Full `isclose` predicate: the comparison plus the `equal_nan` arm when
/// any operand type carries NaN (`equal_nan` names the kernel's int flag).
pub(crate) fn isclose_all_expr(
    ta: &str,
    tb: &str,
    tp: &str,
    te: &str,
    x: &str,
    y: &str,
    rtol: &str,
    atol: &str,
) -> Result<String> {
    let cmp = isclose_expr(ta, tb, tp, te, x, y, rtol, atol)?;
    let nan = isclose_nan_expr(ta, x, tb, y)?;
    Ok(if nan == "0" { cmp } else { format!("(({cmp}) || ((equal_nan != 0) && ({nan})))") })
}

#[cfg(test)]
mod isclose_tests {
    use super::*;

    #[test]
    fn float_expr_compares_in_tolerance_type() {
        let e = isclose_expr("double", "double", "double", "double", "a[i]", "b[i]", "rtol", "atol").unwrap();
        assert_eq!(e, "(fabs((a[i]) - (b[i])) <= (atol) + (rtol) * fabs(b[i]))");
        // f32 operands compared against f64 tolerances: cast before compare
        let e = isclose_expr("float", "float", "float", "double", "a[ia]", "b[ib]", "rtol", "atol").unwrap();
        assert_eq!(e, "(((double)(fabsf((a[ia]) - (b[ib])))) <= (atol) + (rtol) * ((double)(fabsf(b[ib]))))");
    }

    #[test]
    fn half_operand_computes_in_float() {
        let e = isclose_expr("__half", "__half", "__half", "float", "a[ia]", "b[ib]", "rtol", "atol").unwrap();
        assert!(e.contains("fabsf("), "{e}");
        assert!(e.contains("__half2float(a[ia])"), "{e}");
        assert!(e.contains("__half2float(b[ib])"), "{e}");
        // half arithmetic never happens in half: no store-back conversion
        assert!(!e.contains("__float2half"), "{e}");
    }

    #[test]
    fn half_tolerance_refused() {
        assert!(isclose_expr("float", "float", "float", "__half", "a", "b", "rtol", "atol").is_err());
    }

    #[test]
    fn int_expr_takes_magnitude() {
        let e = isclose_expr("int", "int", "int", "double", "a[ia]", "b[ib]", "rtol", "atol").unwrap();
        assert_eq!(
            e,
            "(((double)((((a[ia]) >= (b[ib])) ? ((int)((a[ia]) - (b[ib]))) : ((int)((b[ib]) - (a[ia])))))) \
             <= (atol) + (rtol) * ((double)(((int)(((b[ib]) > (int)0) ? (b[ib]) : ((int)0 - (b[ib])))))))"
        );
        // unsigned: same branch form, so a < b never wraps
        let e = isclose_expr("unsigned char", "unsigned char", "unsigned char", "double", "a", "b", "rtol", "atol")
            .unwrap();
        assert!(e.contains("((a) >= (b)) ? ((unsigned char)((a) - (b))) : ((unsigned char)((b) - (a)))"), "{e}");
    }

    #[test]
    fn complex_expr_uses_magnitude() {
        let e = isclose_expr("rstsr_c64", "rstsr_c64", "rstsr_c64", "double", "a[i]", "b[i]", "rtol", "atol").unwrap();
        assert_eq!(e, "(rstsr_cabs((a[i]) - (b[i])) <= (atol) + (rtol) * rstsr_cabs(b[i]))");
        // complex vs real: real side widens to the complex promotion
        let e = isclose_expr("rstsr_c64", "double", "rstsr_c64", "double", "a[i]", "b[i]", "rtol", "atol").unwrap();
        assert!(e.contains("rstsr_make_complex"), "{e}");
    }

    #[test]
    fn nan_arm_per_dtype() {
        let e = isclose_nan_expr("double", "a[i]", "double", "b[i]").unwrap();
        assert_eq!(e, "((isnan(a[i])) && (isnan(b[i])))");
        let e = isclose_nan_expr("rstsr_c64", "a[i]", "rstsr_c64", "b[i]").unwrap();
        assert_eq!(e, "(((isnan((a[i]).re) || isnan((a[i]).im))) && ((isnan((b[i]).re) || isnan((b[i]).im))))");
        // no NaN on either side: the arm collapses to a literal zero
        assert_eq!(isclose_nan_expr("int", "a", "int", "b").unwrap(), "0");
        assert_eq!(isclose_nan_expr("float", "a", "int", "b").unwrap(), "0");
    }

    #[test]
    fn full_predicate_guards_equal_nan() {
        let e = isclose_all_expr("double", "double", "double", "double", "a[i]", "b[i]", "rtol", "atol").unwrap();
        assert!(e.contains("((equal_nan != 0) && "), "{e}");
        let e = isclose_all_expr("int", "int", "int", "double", "a[i]", "b[i]", "rtol", "atol").unwrap();
        assert!(!e.contains("equal_nan"), "{e}");
    }
}

#[cfg(test)]
mod nonzero_tests {
    use super::nonzero;

    #[test]
    fn count_predicates_cover_real_int_bool_half_and_complex() {
        assert_eq!(nonzero("double", "x"), "((x) != (double)0)");
        assert_eq!(nonzero("unsigned short", "x"), "((x) != (unsigned short)0)");
        assert_eq!(nonzero("bool", "x"), "((x) != (bool)0)");
        assert_eq!(nonzero("__half", "x"), "((__half2float(x)) != 0.0f)");
        assert_eq!(nonzero("__nv_bfloat16", "x"), "((__bfloat162float(x)) != 0.0f)");
        assert_eq!(nonzero("rstsr_c32", "x"), "(((x).re != 0.0) || ((x).im != 0.0))");
        assert_eq!(nonzero("rstsr_c64", "x"), "(((x).re != 0.0) || ((x).im != 0.0))");
    }
}

#[cfg(test)]
mod arithmetic_tests {
    use super::{arith_bin, rem, use_dtk_div_promote};

    fn promoted_div(x: &str, y: &str) -> String {
        if use_dtk_div_promote() {
            format!("rstsr_div_promote({x}, {y})")
        } else {
            format!("((int)({x})) / ((int)({y}))")
        }
    }

    fn zero_only(tc: &str, x: &str, y: &str) -> String {
        format!("(({y}) == 0 ? ({tc})0 : (({tc})(({x}) / ({y}))))")
    }

    fn min_guard(tc: &str, min: &str, x: &str, y: &str) -> String {
        format!("(({y}) == 0 ? ({tc})0 : ((({x}) == {min} && ({y}) == -1) ? (({tc})({x})) : (({tc})(({x}) / ({y})))))")
    }

    fn zero_only_promoted(tc: &str, x: &str, y: &str) -> String {
        format!("(({y}) == 0 ? ({tc})0 : (({tc})(((int)({x})) / ((int)({y})))))")
            .replace(&format!("((int)({x})) / ((int)({y}))"), &promoted_div(x, y))
    }

    fn min_guard_promoted(tc: &str, min: &str, x: &str, y: &str) -> String {
        format!(
            "(({y}) == 0 ? ({tc})0 : ((({x}) == {min} && ({y}) == -1) ? (({tc})({x})) : (({tc})(((int)({x})) / ((int)({y}))))))"
        )
        .replace(&format!("((int)({x})) / ((int)({y}))"), &promoted_div(x, y))
    }

    #[test]
    fn non_division_preserves_plain_expression_bytes() {
        for op in ['+', '-', '*', '|', '&', '^'] {
            for (tx, ty, tc) in [("int", "long long", "int"), ("float", "int", "double"), ("bool", "int", "bool")] {
                assert_eq!(arith_bin(op, tx, ty, tc, "x", "y"), format!("((x) {op} (y))"));
            }
        }
    }

    #[test]
    fn signed_min_guard_uses_common_computation_width() {
        for (tx, ty, tc, min) in [
            ("signed char", "signed char", "signed char", "(-128)"),
            ("short", "short", "short", "(-32768)"),
            ("int", "int", "int", "(-2147483647 - 1)"),
            ("long long", "long long", "long long", "(-9223372036854775807LL - 1)"),
            ("int", "long long", "long long", "(-9223372036854775807LL - 1)"),
            ("long long", "int", "long long", "(-9223372036854775807LL - 1)"),
            ("int", "short", "int", "(-2147483647 - 1)"),
            ("short", "int", "int", "(-2147483647 - 1)"),
        ] {
            let expr = arith_bin('/', tx, ty, tc, "x", "y");
            let expected = if tx == ty && matches!(tx, "signed char" | "short") {
                min_guard_promoted(tc, min, "x", "y")
            } else {
                min_guard(tc, min, "x", "y")
            };
            assert_eq!(expr, expected, "{tx}/{ty}->{tc}");
            let divisions = expr.matches(" / ").count() + expr.matches("rstsr_div_promote(").count();
            assert_eq!(divisions, 1, "{expr}");
        }
    }

    #[test]
    fn small_signed_routes_without_uniform_output_stay_zero_only() {
        for (tx, ty, tc) in [
            ("signed char", "short", "int"),
            ("short", "signed char", "int"),
            ("signed char", "signed char", "int"),
            ("signed char", "signed char", "short"),
            ("signed char", "signed char", "double"),
            ("short", "short", "int"),
            ("short", "short", "double"),
        ] {
            assert_eq!(arith_bin('/', tx, ty, tc, "x", "y"), zero_only_promoted(tc, "x", "y"), "{tx}/{ty}->{tc}");
        }
        assert_eq!(
            arith_bin('/', "signed char", "int", "int", "x", "y"),
            min_guard("int", "(-2147483647 - 1)", "x", "y")
        );
    }

    #[test]
    fn both_integer_real_outputs_always_guard_zero_and_cast_min_arm() {
        assert_eq!(
            arith_bin('/', "int", "int", "float", "a[ia]", "b[ib]"),
            min_guard("float", "(-2147483647 - 1)", "a[ia]", "b[ib]")
        );
        assert_eq!(
            arith_bin('/', "long long", "int", "double", "v", "t[it]"),
            min_guard("double", "(-9223372036854775807LL - 1)", "v", "t[it]")
        );
        assert_eq!(
            arith_bin('/', "signed char", "signed char", "double", "x", "y"),
            zero_only_promoted("double", "x", "y")
        );
        assert_eq!(
            arith_bin('/', "int", "int", "long long", "x", "y"),
            min_guard("long long", "(-2147483647 - 1)", "x", "y")
        );
    }

    #[test]
    fn unsigned_and_signedness_mixed_pairs_keep_zero_only_expression() {
        for (tx, ty, tc) in [
            ("unsigned char", "unsigned char", "unsigned char"),
            ("unsigned long long", "unsigned long long", "unsigned long long"),
            ("int", "unsigned int", "int"),
            ("long long", "unsigned long long", "long long"),
            ("unsigned long long", "long long", "unsigned long long"),
            ("int", "unsigned int", "float"),
            ("unsigned long long", "long long", "double"),
        ] {
            let expr = arith_bin('/', tx, ty, tc, "x", "y");
            let expected = if tx == "unsigned char" && ty == "unsigned char" {
                zero_only_promoted(tc, "x", "y")
            } else {
                zero_only(tc, "x", "y")
            };
            assert_eq!(expr, expected, "{tx}/{ty}->{tc}");
            assert!(!expr.contains("== -1"), "{expr}");
        }
    }

    #[test]
    fn both_integer_non_real_output_keeps_plain_expression() {
        for tc in ["rstsr_c32", "rstsr_c64", "__half", "__nv_bfloat16", "bool"] {
            assert_eq!(arith_bin('/', "int", "int", tc, "x", "y"), "((x) / (y))", "{tc}");
        }
        assert_eq!(
            arith_bin('/', "signed char", "signed char", "rstsr_c64", "x", "y"),
            format!("({})", promoted_div("x", "y"))
        );
    }

    #[test]
    fn non_both_integer_routes_keep_legacy_classifier_bytes() {
        for (tx, ty, tc) in [("float", "float", "int"), ("float", "int", "int"), ("__half", "int", "int")] {
            assert_eq!(arith_bin('/', tx, ty, tc, "x", "y"), zero_only(tc, "x", "y"), "{tx}/{ty}->{tc}");
        }
        for (tx, ty, tc) in [
            ("float", "float", "float"),
            ("double", "int", "double"),
            ("__half", "float", "float"),
            ("rstsr_c64", "int", "rstsr_c64"),
        ] {
            assert_eq!(arith_bin('/', tx, ty, tc, "x", "y"), "((x) / (y))", "{tx}/{ty}->{tc}");
        }
    }

    #[test]
    fn ext_div_guards_the_precast_computation_operands() {
        assert_eq!(
            arith_bin('/', "long long", "long long", "long long", "((long long)(v))", "((long long)(t[it]))"),
            min_guard("long long", "(-9223372036854775807LL - 1)", "((long long)(v))", "((long long)(t[it]))")
        );
        assert_eq!(
            arith_bin('/', "double", "double", "double", "((double)(a[ia]))", "((double)(b[ib]))"),
            "((((double)(a[ia]))) / (((double)(b[ib]))))"
        );
    }

    #[test]
    fn remainder_audit_preserves_zero_and_signed_minus_one_guards() {
        for (tx, ty, tc, x, y, sign_guard) in [
            ("int", "int", "int", "a[ia]", "b[ib]", " || (b[ib]) == -1"),
            ("long long", "int", "long long", "v", "t[it]", " || (t[it]) == -1"),
            ("signed char", "signed char", "signed char", "t[it]", "v", " || (v) == -1"),
            ("short", "short", "int", "t[it]", "b[ib]", " || (b[ib]) == -1"),
            ("int", "unsigned int", "int", "a[ia]", "b[ib]", ""),
            ("unsigned long long", "long long", "unsigned long long", "v", "t[it]", ""),
        ] {
            assert_eq!(
                rem(tx, ty, tc, x, y).unwrap(),
                format!("(({y} == 0{sign_guard}) ? ({tc})0 : ({tc})(({x}) % ({y})))"),
                "{tx}%{ty}->{tc}"
            );
        }
        assert_eq!(rem("double", "double", "double", "x", "y").unwrap(), "rstsr_frem(x, y)");
        assert_eq!(rem("float", "double", "float", "x", "y").unwrap(), "rstsr_fremf(x, y)");
        assert_eq!(rem("float", "float", "double", "x", "y").unwrap(), "rstsr_frem(x, y)");
        assert_eq!(
            rem("rstsr_c64", "double", "rstsr_c64", "x", "y").unwrap(),
            "rstsr_crem(x, rstsr_make_complex((double)(y), 0.0))"
        );
    }

    /// Runtime refusal matrix: complex-to-real and mixed integer/float operands are errors for
    /// every output; mixed complex widths go through component casts.
    #[test]
    fn remainder_refusal_matrix_and_complex_routes() {
        let err = |tx, ty, tc| -> String {
            match rem(tx, ty, tc, "x", "y") {
                Ok(e) => panic!("expected Err for {tx} % {ty} -> {tc}, got {e}"),
                Err(e) => format!("{:?}", e.inner),
            }
        };
        for (tx, ty, tc) in [
            ("rstsr_c32", "rstsr_c32", "float"),
            ("rstsr_c64", "double", "double"),
            ("rstsr_c32", "int", "int"),
            ("rstsr_c32", "rstsr_c32", "bool"),
            ("int", "rstsr_c64", "double"),
        ] {
            let msg = err(tx, ty, tc);
            assert!(msg.contains("rem: no kernel for") && msg.contains("complex-to-real cast has no kernel"), "{msg}");
        }
        for (tx, ty, tc) in [
            ("float", "int", "int"),
            ("int", "double", "double"),
            ("float", "int", "rstsr_c64"),
            ("int", "__half", "__half"),
        ] {
            let msg = err(tx, ty, tc);
            assert!(msg.contains("mixed integer/float operands have no kernel"), "{msg}");
        }
        // Complex routes: mixed widths via component casts, real widening, same width identity.
        assert_eq!(
            rem("rstsr_c32", "rstsr_c64", "rstsr_c64", "x", "y").unwrap(),
            "rstsr_crem(rstsr_make_complex((double)(x.re), (double)(x.im)), y)"
        );
        assert_eq!(
            rem("rstsr_c64", "rstsr_c32", "rstsr_c32", "x", "y").unwrap(),
            "rstsr_crem(rstsr_make_complex((float)(x.re), (float)(x.im)), y)"
        );
        assert_eq!(
            rem("float", "rstsr_c64", "rstsr_c64", "x", "y").unwrap(),
            "rstsr_crem(rstsr_make_complex((double)(x), 0.0), y)"
        );
        assert_eq!(
            rem("rstsr_c64", "int", "rstsr_c64", "x", "y").unwrap(),
            "rstsr_crem(x, rstsr_make_complex((double)(y), 0.0))"
        );
        // int/real operands widen to a complex output; only mixed int/float is refused
        assert_eq!(
            rem("int", "rstsr_c64", "rstsr_c64", "x", "y").unwrap(),
            "rstsr_crem(rstsr_make_complex((double)(x), 0.0), y)"
        );
        assert_eq!(
            rem("double", "rstsr_c32", "rstsr_c32", "x", "y").unwrap(),
            "rstsr_crem(rstsr_make_complex((float)(x), 0.0f), y)"
        );
        assert_eq!(rem("rstsr_c32", "rstsr_c32", "rstsr_c32", "x", "y").unwrap(), "rstsr_crem(x, y)");
        assert_eq!(rem("rstsr_c64", "rstsr_c64", "rstsr_c64", "x", "y").unwrap(), "rstsr_crem(x, y)");
    }
}
