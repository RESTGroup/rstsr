use duplicate::duplicate_item;
use num::{Float, Integer};

/// Extension trait for real types (floats and integers included).
pub trait ExtReal: Clone {
    /// Computes the floor division of two numbers.
    fn ext_floor_divide(self, other: Self) -> Self;

    /// Rounds toward negative infinity to an integral value — the array-API `floor`.
    ///
    /// Identity for integer types (already integral).
    fn ext_floor(self) -> Self;

    /// Rounds toward positive infinity to an integral value — the array-API `ceil`.
    ///
    /// Identity for integer types.
    fn ext_ceil(self) -> Self;

    /// Rounds toward zero to an integral value — the array-API `trunc`.
    ///
    /// Identity for integer types.
    fn ext_trunc(self) -> Self;

    /// Returns the minimum of two numbers.
    ///
    /// # Note
    ///
    /// For floats, NaN propagates (the array-API rule): if either operand is NaN, the result is
    /// NaN. When equal float operands are compared — including `+0.0` and `-0.0` — the second
    /// operand (`other`) is returned, so a signed-zero tie is deterministic and follows operand
    /// order. That tie-break differs from IEEE 754-2019 `minimum`, which always yields `-0.0` for
    /// a mixed-sign zero pair.
    fn ext_min(self, other: Self) -> Self;

    /// The minimum value that can be represented by this type.
    fn ext_min_value() -> Self;

    /// The identity element for `ext_min`-based reductions: the value `v` with
    /// `ext_min(v, x) == x` for every non-NaN `x`.
    ///
    /// Defaults to [`ExtReal::ext_max_value`]. Float types override this with
    /// `+INFINITY`, so an all-`+inf` input reduces to `+inf` instead of `MAX`.
    fn ext_min_identity() -> Self {
        Self::ext_max_value()
    }

    /// Returns the maximum of two numbers.
    ///
    /// # Note
    ///
    /// For floats, NaN propagates (the array-API rule): if either operand is NaN, the result is
    /// NaN. When equal float operands are compared — including `+0.0` and `-0.0` — the second
    /// operand (`other`) is returned, so a signed-zero tie is deterministic and follows operand
    /// order. That tie-break differs from IEEE 754-2019 `maximum`, which always yields `+0.0` for
    /// a mixed-sign zero pair.
    fn ext_max(self, other: Self) -> Self;

    /// The maximum value that can be represented by this type.
    fn ext_max_value() -> Self;

    /// The identity element for `ext_max`-based reductions: the value `v` with
    /// `ext_max(v, x) == x` for every non-NaN `x`.
    ///
    /// Defaults to [`ExtReal::ext_min_value`]. Float types override this with
    /// `-INFINITY`, so an all-`-inf` input reduces to `-inf` instead of `MIN`.
    fn ext_max_identity() -> Self {
        Self::ext_min_value()
    }

    /// Determines whether the sign bit is set — the array-API `signbit`.
    ///
    /// Follows IEEE 754: true for negative values, `-0.0` and negatively
    /// signed NaN; always false for unsigned integers.
    fn ext_signbit(self) -> bool;
}

#[duplicate_item(T; [u8]; [u16]; [u32]; [u64]; [u128]; [usize];)]
impl ExtReal for T {
    fn ext_signbit(self) -> bool {
        false
    }
    fn ext_floor_divide(self, other: Self) -> Self {
        Integer::div_floor(&self, &other)
    }
    fn ext_floor(self) -> Self {
        self
    }
    fn ext_ceil(self) -> Self {
        self
    }
    fn ext_trunc(self) -> Self {
        self
    }
    fn ext_min(self, other: Self) -> Self {
        Ord::min(self, other)
    }
    fn ext_min_value() -> Self {
        Self::MIN
    }
    fn ext_max(self, other: Self) -> Self {
        Ord::max(self, other)
    }
    fn ext_max_value() -> Self {
        Self::MAX
    }
}

#[duplicate_item(T; [i8]; [i16]; [i32]; [i64]; [i128]; [isize];)]
impl ExtReal for T {
    fn ext_signbit(self) -> bool {
        self < 0
    }
    fn ext_floor_divide(self, other: Self) -> Self {
        Integer::div_floor(&self, &other)
    }
    fn ext_floor(self) -> Self {
        self
    }
    fn ext_ceil(self) -> Self {
        self
    }
    fn ext_trunc(self) -> Self {
        self
    }
    fn ext_min(self, other: Self) -> Self {
        Ord::min(self, other)
    }
    fn ext_min_value() -> Self {
        Self::MIN
    }
    fn ext_max(self, other: Self) -> Self {
        Ord::max(self, other)
    }
    fn ext_max_value() -> Self {
        Self::MAX
    }
}

#[duplicate_item(T; [f32]; [f64];)]
impl ExtReal for T {
    fn ext_signbit(self) -> bool {
        // sign bit, not `< 0`: true for -0.0 and negatively-signed NaN
        Float::is_sign_negative(self)
    }
    fn ext_floor_divide(self, other: Self) -> Self {
        Float::floor(self / other)
    }
    fn ext_floor(self) -> Self {
        Float::floor(self)
    }
    fn ext_ceil(self) -> Self {
        Float::ceil(self)
    }
    fn ext_trunc(self) -> Self {
        Float::trunc(self)
    }
    fn ext_min(self, other: Self) -> Self {
        if self.is_nan() {
            self
        } else if other.is_nan() {
            other
        } else if self < other {
            self
        } else {
            other
        }
    }
    fn ext_min_value() -> Self {
        Self::MIN
    }
    fn ext_max(self, other: Self) -> Self {
        if self.is_nan() {
            self
        } else if other.is_nan() {
            other
        } else if self > other {
            self
        } else {
            other
        }
    }
    fn ext_max_value() -> Self {
        Self::MAX
    }
    fn ext_min_identity() -> Self {
        Self::INFINITY
    }
    fn ext_max_identity() -> Self {
        Self::NEG_INFINITY
    }
}

#[cfg(feature = "half")]
#[duplicate_item(T; [half::f16]; [half::bf16];)]
impl ExtReal for T {
    fn ext_signbit(self) -> bool {
        Float::is_sign_negative(self)
    }
    fn ext_floor_divide(self, other: Self) -> Self {
        Float::floor(self / other)
    }
    fn ext_floor(self) -> Self {
        Float::floor(self)
    }
    fn ext_ceil(self) -> Self {
        Float::ceil(self)
    }
    fn ext_trunc(self) -> Self {
        Float::trunc(self)
    }
    fn ext_min(self, other: Self) -> Self {
        if self.is_nan() {
            self
        } else if other.is_nan() {
            other
        } else if self < other {
            self
        } else {
            other
        }
    }
    fn ext_min_value() -> Self {
        Self::MIN
    }
    fn ext_max(self, other: Self) -> Self {
        if self.is_nan() {
            self
        } else if other.is_nan() {
            other
        } else if self > other {
            self
        } else {
            other
        }
    }
    fn ext_max_value() -> Self {
        Self::MAX
    }
    fn ext_min_identity() -> Self {
        Self::INFINITY
    }
    fn ext_max_identity() -> Self {
        Self::NEG_INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_float_identities_are_infinities() {
        assert_eq!(f32::ext_min_identity(), f32::INFINITY);
        assert_eq!(f32::ext_max_identity(), f32::NEG_INFINITY);
        assert_eq!(f64::ext_min_identity(), f64::INFINITY);
        assert_eq!(f64::ext_max_identity(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_integer_identities_are_extrema() {
        assert_eq!(i8::ext_min_identity(), i8::MAX);
        assert_eq!(i8::ext_max_identity(), i8::MIN);
        assert_eq!(i16::ext_min_identity(), i16::MAX);
        assert_eq!(i16::ext_max_identity(), i16::MIN);
        assert_eq!(i32::ext_min_identity(), i32::MAX);
        assert_eq!(i32::ext_max_identity(), i32::MIN);
        assert_eq!(i64::ext_min_identity(), i64::MAX);
        assert_eq!(i64::ext_max_identity(), i64::MIN);
        assert_eq!(isize::ext_min_identity(), isize::MAX);
        assert_eq!(isize::ext_max_identity(), isize::MIN);
        assert_eq!(u8::ext_min_identity(), u8::MAX);
        assert_eq!(u8::ext_max_identity(), u8::MIN);
        assert_eq!(u16::ext_min_identity(), u16::MAX);
        assert_eq!(u16::ext_max_identity(), u16::MIN);
        assert_eq!(u32::ext_min_identity(), u32::MAX);
        assert_eq!(u32::ext_max_identity(), u32::MIN);
        assert_eq!(u64::ext_min_identity(), u64::MAX);
        assert_eq!(u64::ext_max_identity(), u64::MIN);
        assert_eq!(usize::ext_min_identity(), usize::MAX);
        assert_eq!(usize::ext_max_identity(), usize::MIN);
    }

    #[cfg(feature = "half")]
    #[test]
    fn test_half_identities_are_infinities() {
        assert_eq!(half::f16::ext_min_identity(), half::f16::INFINITY);
        assert_eq!(half::f16::ext_max_identity(), half::f16::NEG_INFINITY);
        assert_eq!(half::bf16::ext_min_identity(), half::bf16::INFINITY);
        assert_eq!(half::bf16::ext_max_identity(), half::bf16::NEG_INFINITY);
    }

    #[test]
    fn test_identity_extremes_under_ext_min_max() {
        // identity is neutral under the folding function for finite values
        assert_eq!(f64::ext_min_identity().ext_min(1.0), 1.0);
        assert_eq!(f64::ext_max_identity().ext_max(1.0), 1.0);
        assert_eq!(i32::ext_min_identity().ext_min(-7), -7);
        assert_eq!(i32::ext_max_identity().ext_max(9), 9);
        // all-extreme inputs keep the identity: min([+inf]) = +inf, max([-inf]) = -inf
        assert_eq!(f64::ext_min_identity().ext_min(f64::INFINITY), f64::INFINITY);
        assert_eq!(f64::ext_max_identity().ext_max(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(f32::ext_min_identity().ext_min(f32::INFINITY), f32::INFINITY);
        assert_eq!(f32::ext_max_identity().ext_max(f32::NEG_INFINITY), f32::NEG_INFINITY);
    }
}
