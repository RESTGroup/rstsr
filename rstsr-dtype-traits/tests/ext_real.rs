//! Integration tests for `ExtReal` float ordering: NaN propagation and the
//! deterministic second-operand tie-break.

use rstsr_dtype_traits::ExtReal;

#[test]
fn float_min_max_are_deterministic_on_equal_values() {
    macro_rules! check {
        ($t:ty) => {{
            let pz = 0.0 as $t;
            let nz = -0.0 as $t;
            // Equal operands (including a +0.0/-0.0 pair) return the second operand.
            assert_eq!(pz.ext_min(nz).to_bits(), nz.to_bits());
            assert_eq!(nz.ext_min(pz).to_bits(), pz.to_bits());
            assert_eq!(pz.ext_max(nz).to_bits(), nz.to_bits());
            assert_eq!(nz.ext_max(pz).to_bits(), pz.to_bits());
            // Strict ordering still chooses the extremum.
            assert_eq!((1.0 as $t).ext_min(2.0), 1.0);
            assert_eq!((4.0 as $t).ext_min(3.0), 3.0);
            assert_eq!((2.0 as $t).ext_max(1.0), 2.0);
            assert_eq!((3.0 as $t).ext_max(4.0), 4.0);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn float_min_max_propagate_nan_payloads() {
    macro_rules! check {
        ($t:ty, $payload:expr, $other:expr) => {{
            let payload = <$t>::from_bits($payload);
            let other_nan = <$t>::from_bits($other);
            let one = 1.0 as $t;
            for got in [payload.ext_min(one), one.ext_min(payload), payload.ext_max(one), one.ext_max(payload)] {
                assert_eq!(got.to_bits(), payload.to_bits());
            }
            // Two NaNs keep the first operand.
            assert_eq!(payload.ext_min(other_nan).to_bits(), payload.to_bits());
            assert_eq!(payload.ext_max(other_nan).to_bits(), payload.to_bits());
        }};
    }
    check!(f32, 0x7fc1_2345, 0x7fc0_0001);
    check!(f64, 0x7ff8_1234_5678_9abc, 0x7ff8_0000_0000_0001);
}

#[cfg(feature = "half")]
#[test]
fn half_min_max_ties_and_nan_are_deterministic() {
    use half::{bf16, f16};
    macro_rules! check {
        ($t:ty, $pz:expr, $nz:expr, $payload:expr, $other:expr) => {{
            let pz = <$t>::from_bits($pz);
            let nz = <$t>::from_bits($nz);
            assert_eq!(pz.ext_min(nz).to_bits(), nz.to_bits());
            assert_eq!(nz.ext_min(pz).to_bits(), pz.to_bits());
            assert_eq!(pz.ext_max(nz).to_bits(), nz.to_bits());
            assert_eq!(nz.ext_max(pz).to_bits(), pz.to_bits());
            let payload = <$t>::from_bits($payload);
            let other_nan = <$t>::from_bits($other);
            let one = <$t>::ONE;
            for got in [payload.ext_min(one), one.ext_min(payload), payload.ext_max(one), one.ext_max(payload)] {
                assert_eq!(got.to_bits(), payload.to_bits());
            }
            assert_eq!(payload.ext_min(other_nan).to_bits(), payload.to_bits());
            assert_eq!(payload.ext_max(other_nan).to_bits(), payload.to_bits());
        }};
    }
    check!(f16, 0x0000, 0x8000, 0x7e01, 0x7e02);
    check!(bf16, 0x0000, 0x8000, 0x7fc1, 0x7fc2);
}

#[test]
fn integer_min_max_keep_ordering() {
    assert_eq!((-3i32).ext_min(2), -3);
    assert_eq!((-3i32).ext_max(2), 2);
    assert_eq!(5isize.ext_min(-2), -2);
    assert_eq!(5usize.ext_max(7), 7);
    assert_eq!(7usize.ext_min(7), 7);
}
