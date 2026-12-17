//! New elementwise families (2026-10-23 wave): rem, bitwise, compound
//! assigns, promoting binaries, non-transcendental unaries, complex
//! transcendentals, where/clip — all against DeviceCpuSerial parity.
//!
//! The `regression_*` cases are pre-merge fixes of this branch's own bugs
//! (no issue numbers yet); move them to `tests/issues/<n>` once filed.

use crate::backend::dtype::{CudaArith, CudaDType};
use crate::backend::prelude_dev::*;
use crate::backend::registry::is_available;
use rstsr::prelude::*;

/// Layout-ordered host values of a tensor (D2H through the trusted CPU
/// device, so strided views gather correctly).
fn host<R, T, B, D>(t: &TensorAny<R, T, B, D>) -> Vec<T>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    T: Clone + Send + Sync + 'static,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    let raw = t.to_raw_f().rstsr_unwrap();
    DeviceToCpuAPI::<T>::to_cpu_vec::<DataOwned<<B as DeviceRawAPI<T>>::Raw>>(&Storage::new(
        DataOwned::from(raw),
        t.device().clone(),
    ))
    .rstsr_unwrap()
}

/// Layout-ordered host values of an f64 tensor (N-d safe).
fn host_nd<'a, Tr, B, D>(t: &TensorAny<Tr, f64, B, D>) -> Vec<f64>
where
    Tr: DataAPI<Data = <B as DeviceRawAPI<f64>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<f64> + DeviceToCpuAPI<f64> + DeviceCreationAnyAPI<f64> + OpAssignArbitaryAPI<f64, D, D>,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<f64>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

macro_rules! host_flat {
    ($tensor:expr) => {
        host(&$tensor.into_contig(RowMajor).into_shape([-1]))
    };
}

macro_rules! require_device {
    () => {
        if !is_available() {
            eprintln!("skipping: no device visible");
            return;
        }
    };
}

#[test]
fn new_ops_rem_bitwise_assign() {
    require_device!();
    let dc = DeviceCpuSerial::default();
    let dg = DeviceCuda::new(0);
    let n = 1000usize;

    // rem f64 incl. negative dividends (NumPy sign-fixing remainder)
    let ag = rt::linspace((-10.0, 10.0, n, &dg));
    let bg = rt::linspace((0.5, 3.5, n, &dg));
    let ac = rt::linspace((-10.0, 10.0, n, &dc));
    let bc = rt::linspace((0.5, 3.5, n, &dc));
    let rg = host(&rt::rem(&ag, &bg));
    let rc = host(&rt::rem(&ac, &bc));
    let md = rg.iter().zip(&rc).map(|(x, y): (&f64, &f64)| (x - y).abs()).fold(0.0f64, f64::max);
    assert!(md < 1e-12, "rem f64 max_diff = {md:e}");

    // rem i32 with negative dividends
    let ig = rt::arange((-20i32, 20, 1, &dg)).into_shape([8, 5]);
    let ig2 = rt::full(([8, 5], 3i32, &dg));
    let ic = rt::arange((-20i32, 20, 1, &dc)).into_shape([8, 5]);
    let ic2 = rt::full(([8, 5], 3i32, &dc));
    let hg: Vec<i32> = host(&rt::rem(&ig, &ig2).into_shape([40]));
    let hc: Vec<i32> = host(&rt::rem(&ic, &ic2).into_shape([40]));
    assert_eq!(hg, hc);

    // bitwise families on i64
    let xg = rt::arange((0i64, 1000, 1, &dg));
    let yg = rt::arange((0i64, 1000, 1, &dg)).mul(3);
    let xc = rt::arange((0i64, 1000, 1, &dc));
    let yc = rt::arange((0i64, 1000, 1, &dc)).mul(3);
    assert_eq!(host(&rt::bitxor(&xg, &yg)), host(&rt::bitxor(&xc, &yc)));
    assert_eq!(host(&rt::bitand(&xg, &yg)), host(&rt::bitand(&xc, &yc)));
    assert_eq!(host(&rt::bitor(&xg, &yg)), host(&rt::bitor(&xc, &yc)));
    let sh2g: Tensor<i64, _, _> = rt::full(([1000], 2i64, &dg));
    let sh2c: Tensor<i64, _, _> = rt::full(([1000], 2i64, &dc));
    assert_eq!(host(&rt::shl(&xg, &sh2g)), host(&rt::shl(&xc, &sh2c)));
    assert_eq!(host(&rt::shr(&xg, &sh2g)), host(&rt::shr(&xc, &sh2c)));

    // compound assign with transposed RHS (write-ordering discipline)
    let owng = rt::arange((0.0f64, 4096.0, 1.0, &dg)).into_shape([64, 64]);
    let viewg = owng.view();
    let srcg = viewg.swapaxes(0, 1);
    let mut mg = rt::arange((0.0f64, 4096.0, 1.0, &dg)).into_shape([64, 64]);
    rt::add_assign(&mut mg, &srcg);
    let ownc = rt::arange((0.0f64, 4096.0, 1.0, &dc)).into_shape([64, 64]);
    let viewc = ownc.view();
    let srcc = viewc.swapaxes(0, 1);
    let mut mc = rt::arange((0.0f64, 4096.0, 1.0, &dc)).into_shape([64, 64]);
    rt::add_assign(&mut mc, &srcc);
    assert_eq!(host_nd(&mg), host_nd(&mc));

    // scalar compound: m *= 2.5 (owned scalar form); the strided-RHS
    // tensor form is covered by the transposed add_assign above
    let mut mg2 = rt::arange((0.0f64, 100.0, 1.0, &dg)).into_shape([10, 10]);
    rt::mul_assign(&mut mg2, 2.5);
    let mut mc2 = rt::arange((0.0f64, 100.0, 1.0, &dc)).into_shape([10, 10]);
    rt::mul_assign(&mut mc2, 2.5);
    assert_eq!(host_nd(&mg2), host_nd(&mc2));
}

#[test]
fn new_ops_promoting_binaries() {
    require_device!();
    let dc = DeviceCpuSerial::default();
    let dg = DeviceCuda::new(0);
    let n = 1000usize;

    // pow
    let pg = rt::linspace((0.0, 4.0, n, &dg));
    let eg = rt::linspace((0.0, 2.0, n, &dg));
    let pc = rt::linspace((0.0, 4.0, n, &dc));
    let ec = rt::linspace((0.0, 2.0, n, &dc));
    let pgv: Vec<f64> = host(&rt::pow(&pg, &eg));
    let pcv: Vec<f64> = host(&rt::pow(&pc, &ec));
    let md = pgv.iter().zip(&pcv).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    assert!(md < 1e-12, "pow max_diff = {md:e}");

    // atan2/hypot/floor_divide/max/min
    let v1g = rt::linspace((-3.0, 3.0, n, &dg));
    let v2g = rt::linspace((0.5, 2.0, n, &dg));
    let v1c = rt::linspace((-3.0, 3.0, n, &dc));
    let v2c = rt::linspace((0.5, 2.0, n, &dc));
    let pairs = [
        ("atan2", host(&rt::atan2(&v1g, &v2g)), host(&rt::atan2(&v1c, &v2c))),
        ("hypot", host(&rt::hypot(&v1g, &v2g)), host(&rt::hypot(&v1c, &v2c))),
        // floordiv is discontinuous at integer ratios and the two linspace
        // evaluations may differ by 1 ulp — compare on dyadic inputs instead
        (
            "floordiv",
            host(&rt::floor_divide(
                &rt::asarray((vec![-3.0f64, -1.5, 0.5, 2.0], &dg)),
                &rt::asarray((vec![0.5f64, 2.0, -1.5, 0.5], &dg)),
            )),
            host(&rt::floor_divide(
                &rt::asarray((vec![-3.0f64, -1.5, 0.5, 2.0], &dc)),
                &rt::asarray((vec![0.5f64, 2.0, -1.5, 0.5], &dc)),
            )),
        ),
        ("max", host(&rt::maximum(&v1g, &v2g)), host(&rt::maximum(&v1c, &v2c))),
        ("min", host(&rt::minimum(&v1g, &v2g)), host(&rt::minimum(&v1c, &v2c))),
    ];
    for (name, hg, hc) in pairs {
        let md = hg.iter().zip(&hc).map(|(x, y): (&f64, &f64)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(md < 1e-12, "{name} max_diff = {md:e}");
    }

    // NaN propagation in maximum/minimum (CPU ext_max semantics)
    let nang = rt::asarray((vec![1.0f64, f64::NAN, 3.0], &dg));
    let other = rt::asarray((vec![2.0f64, 4.0, f64::NAN], &dg));
    let mg = host(&rt::maximum(&nang, &other));
    assert!(mg[1].is_nan() && mg[2].is_nan() && mg[0] == 2.0);

    // floor_divide int signs
    let ig = rt::arange((-7i64, 8, 1, &dg));
    let ig2: Tensor<i64, _, _> = rt::full(([15], 3i64, &dg));
    let ic = rt::arange((-7i64, 8, 1, &dc));
    let ic2: Tensor<i64, _, _> = rt::full(([15], 3i64, &dc));
    assert_eq!(host(&rt::floor_divide(&ig, &ig2)), host(&rt::floor_divide(&ic, &ic2)));
}

fn assert_f64_bits(actual: &[f64], expected: &[f64], message: &str) {
    assert_eq!(actual.len(), expected.len(), "{message}");
    for (index, (x, y)) in actual.iter().zip(expected).enumerate() {
        assert!((x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(), "{message}[{index}]: {x:e} vs {y:e}");
    }
}

#[test]
fn regression_extrema_promotion_semantics() {
    require_device!();
    let dg = DeviceCuda::new(0);

    let signed = rt::asarray((vec![-1i32, 2_147_483_647, -2_147_483_648], &dg));
    let unsigned = rt::asarray((vec![1u32, 0, 2_147_483_648], &dg));
    let maximum: Tensor<i64, _, _> = rt::maximum(&signed, &unsigned);
    let minimum: Tensor<i64, _, _> = rt::minimum(&unsigned, &signed);
    assert_eq!(host(&maximum), vec![1i64, 2_147_483_647, 2_147_483_648]);
    assert_eq!(host(&minimum), vec![-1i64, 0, -2_147_483_648]);

    let small = rt::asarray((vec![16_777_216.0f32, 1.5, -2.0], &dg));
    let large = rt::asarray((vec![16_777_217i64, -3, 2], &dg));
    let maximum: Tensor<f64, _, _> = rt::maximum(&small, &large);
    let minimum: Tensor<f64, _, _> = rt::minimum(&large, &small);
    assert_eq!(host(&maximum), vec![16_777_217.0, 1.5, 2.0]);
    assert_eq!(host(&minimum), vec![16_777_216.0, -3.0, -2.0]);

    macro_rules! nan_payload {
        ($t:ty, $a:expr, $b:expr) => {{
            let nan_a = <$t>::from_bits($a);
            let nan_b = <$t>::from_bits($b);
            let a = rt::asarray((vec![nan_a], &dg));
            let b = rt::asarray((vec![nan_b], &dg));
            let one = rt::asarray((vec![1 as $t], &dg));
            for out in [rt::maximum(&a, &one), rt::maximum(&one, &a), rt::minimum(&a, &one), rt::minimum(&one, &a)] {
                assert_eq!(host(&out)[0].to_bits(), nan_a.to_bits());
            }
            for out in [rt::maximum(&a, &b), rt::minimum(&a, &b)] {
                assert_eq!(host(&out)[0].to_bits(), nan_a.to_bits());
            }
            for out in [rt::maximum(&b, &a), rt::minimum(&b, &a)] {
                assert_eq!(host(&out)[0].to_bits(), nan_b.to_bits());
            }
        }};
    }
    nan_payload!(f32, 0x7fc1_2345, 0x7fc5_4321);
    nan_payload!(f64, 0x7ff8_1234_5678_9abc, 0x7ff8_abcd_ef01_2345);

    let widened_nan = rt::asarray((vec![f32::from_bits(0x7fc1_2345)], &dg));
    let finite = rt::asarray((vec![2.0f64], &dg));
    for out in [rt::maximum(&widened_nan, &finite), rt::maximum(&finite, &widened_nan)] {
        assert!(host(&out)[0].is_nan());
    }
    for out in [rt::minimum(&widened_nan, &finite), rt::minimum(&finite, &widened_nan)] {
        assert!(host(&out)[0].is_nan());
    }

    let zeros32 = rt::asarray((vec![-0.0f32, 0.0], &dg));
    let zeros64 = rt::asarray((vec![0.0f64, -0.0], &dg));
    for (op, expected) in [
        (rt::maximum(&zeros32, &zeros64), vec![0.0f64.to_bits(), (-0.0f64).to_bits()]),
        (rt::maximum(&zeros64, &zeros32), vec![(-0.0f64).to_bits(), 0.0f64.to_bits()]),
        (rt::minimum(&zeros32, &zeros64), vec![0.0f64.to_bits(), (-0.0f64).to_bits()]),
        (rt::minimum(&zeros64, &zeros32), vec![(-0.0f64).to_bits(), 0.0f64.to_bits()]),
    ] {
        let values = host(&op);
        assert_eq!(values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected);
    }
}

#[test]
fn regression_extrema_promotion_methods_and_cache() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let small = rt::asarray((vec![16_777_216.0f32, 1.5, -2.0], &dg));
    let small_c = rt::asarray((vec![16_777_216.0f32, 1.5, -2.0], &dc));
    let large = rt::asarray((vec![16_777_217i64, -3, 2], &dg));
    let maximum: Tensor<f64, _, _> = rt::maximum(&small, &large);
    let minimum: Tensor<f64, _, _> = rt::minimum(&large, &small);
    let maximum_scalar: Tensor<f64, _, _> = rt::maximum(&small, 16_777_217i64);
    let minimum_scalar: Tensor<f64, _, _> = rt::minimum(16_777_217i64, &small);
    assert_eq!(host(&maximum), vec![16_777_217.0, 1.5, 2.0]);
    assert_eq!(host(&minimum), vec![16_777_216.0, -3.0, -2.0]);
    assert_eq!(host(&maximum_scalar), host(&rt::maximum(&small_c, 16_777_217i64)));
    assert_eq!(host(&minimum_scalar), host(&rt::minimum(16_777_217i64, &small_c)));

    let dividends = rt::asarray((vec![8.0f32, 9.0, 10.0], &dg));
    let dividends_c = rt::asarray((vec![8.0f32, 9.0, 10.0], &dc));
    let floor: Tensor<f64, _, _> = rt::floor_divide(&dividends, 1.5f64);
    let floor_left: Tensor<f64, _, _> = rt::floor_divide(7i64, &dividends);
    assert_eq!(host(&floor), host(&rt::floor_divide(&dividends_c, 1.5f64)));
    assert_eq!(host(&floor_left), host(&rt::floor_divide(7i64, &dividends_c)));

    let flags = rt::asarray((vec![true, false, true], &dg));
    let values = rt::asarray((vec![-2i16, 3, 4], &dg));
    assert_eq!(host(&rt::maximum(&flags, &values)), vec![1i16, 3, 4]);
    assert_eq!(host(&rt::maximum(&values, &flags)), vec![1i16, 3, 4]);
    assert_eq!(host(&rt::minimum(&values, &flags)), vec![-2i16, 0, 1]);
    assert_eq!(host(&rt::minimum(&flags, &values)), vec![-2i16, 0, 1]);
    assert_eq!(host(&rt::floor_divide(&flags, &values)), vec![-1i16, 0, 0]);
    assert_eq!(host(&rt::floor_divide(&values, &flags)), vec![-2i16, 0, 4]);

    // Same output type, different input type: the second call must compile a distinct kernel.
    let small = rt::asarray((vec![16_777_216.0f32], &dg));
    let large = rt::asarray((vec![16_777_217.0f64], &dg));
    let other = rt::asarray((vec![16_777_216.5f64], &dg));
    assert_eq!(host(&rt::maximum(&small, &other)), vec![16_777_216.5]);
    assert_eq!(host(&rt::maximum(&large, &other)), vec![16_777_217.0]);
    assert_eq!(host(&rt::minimum(&small, &other)), vec![16_777_216.0]);
    assert_eq!(host(&rt::minimum(&large, &other)), vec![16_777_216.5]);
    assert_eq!(host(&rt::floor_divide(&small, 1.5f64)), vec![11_184_810.0]);
    assert_eq!(host(&rt::floor_divide(&large, 1.5f64)), vec![11_184_811.0]);

    // Scalar role reversal changes both the parameter types and noncommutative operand order.
    let positive_zero = rt::asarray((vec![0.0f32], &dg));
    assert_eq!(host(&rt::maximum(-0.0f64, &positive_zero))[0].to_bits(), 0.0f64.to_bits());
    assert_eq!(host(&rt::maximum(&positive_zero, -0.0f64))[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(host(&rt::minimum(-0.0f64, &positive_zero))[0].to_bits(), 0.0f64.to_bits());
    assert_eq!(host(&rt::minimum(&positive_zero, -0.0f64))[0].to_bits(), (-0.0f64).to_bits());
    let values = rt::asarray((vec![8.0f32, 9.0, 10.0], &dg));
    assert_eq!(host(&rt::floor_divide(7i64, &values)), vec![0.0, 0.0, 0.0]);
    assert_eq!(host(&rt::floor_divide(&values, 7i64)), vec![1.0, 1.0, 1.0]);
}

#[test]
fn regression_floor_divide_promotion_semantics() {
    require_device!();
    let dg = DeviceCuda::new(0);

    macro_rules! signed_min_guard {
        ($t:ty, $min_div_3:expr, $min_div_neg_3:expr) => {{
            let min = <$t>::MIN;
            let dividend = rt::asarray((vec![min, min, -7, 5], &dg));
            let minus_one = rt::asarray((vec![-1 as $t; 4], &dg));
            let out: Tensor<$t, _, _> = rt::floor_divide(&dividend, &minus_one);
            assert_eq!(host(&out), vec![min, min, 7, -5]);
            let out: Tensor<$t, _, _> = rt::floor_divide(&dividend, -1 as $t);
            assert_eq!(host(&out), vec![min, min, 7, -5]);
            let out: Tensor<$t, _, _> = rt::floor_divide(min, &minus_one);
            assert_eq!(host(&out), vec![min; 4]);

            let zero = rt::asarray((vec![0 as $t; 4], &dg));
            let out: Tensor<$t, _, _> = rt::floor_divide(&dividend, &zero);
            assert_eq!(host(&out), vec![0 as $t; 4]);
            let out: Tensor<$t, _, _> = rt::floor_divide(&dividend, 0 as $t);
            assert_eq!(host(&out), vec![0 as $t; 4]);
            let out: Tensor<$t, _, _> = rt::floor_divide(0 as $t, &dividend);
            assert_eq!(host(&out), vec![0 as $t; 4]);

            let divisor = rt::asarray((vec![3 as $t, -3, 2, -2], &dg));
            let out: Tensor<$t, _, _> = rt::floor_divide(&dividend, &divisor);
            assert_eq!(host(&out), vec![$min_div_3, $min_div_neg_3, -4, -3]);
        }};
    }
    signed_min_guard!(i8, -43, 42);
    signed_min_guard!(i16, -10_923, 10_922);
    signed_min_guard!(i32, -715_827_883, 715_827_882);
    signed_min_guard!(i64, -3_074_457_345_618_258_603, 3_074_457_345_618_258_602);

    let min64 = rt::asarray((vec![i64::MIN, i64::MIN], &dg));
    let minus_one8 = rt::asarray((vec![-1i8, -1], &dg));
    let mixed: Tensor<i64, _, _> = rt::floor_divide(&min64, &minus_one8);
    assert_eq!(host(&mixed), vec![i64::MIN; 2]);
    let mixed: Tensor<i64, _, _> = rt::floor_divide(&min64, -1i8);
    assert_eq!(host(&mixed), vec![i64::MIN; 2]);
    let mixed: Tensor<i64, _, _> = rt::floor_divide(i64::MIN, &minus_one8);
    assert_eq!(host(&mixed), vec![i64::MIN; 2]);
    let zero8 = rt::asarray((vec![0i8, 0], &dg));
    assert_eq!(host(&rt::floor_divide(&min64, &zero8)), vec![0i64; 2]);
    assert_eq!(host(&rt::floor_divide(&min64, 0i8)), vec![0i64; 2]);
    assert_eq!(host(&rt::floor_divide(0i64, &min64)), vec![0i64; 2]);

    let unsigned = rt::asarray((vec![7u64, 8, 9, 10], &dg));
    let divisor = rt::asarray((vec![2u64, 3, 2, 4], &dg));
    assert_eq!(host(&rt::floor_divide(&unsigned, &divisor)), vec![3u64, 2, 4, 2]);
    assert_eq!(host(&rt::floor_divide(&unsigned, 0u64)), vec![0u64; 4]);
    let small_unsigned = rt::asarray((vec![7u8, 8, 9], &dg));
    let wide_unsigned = rt::asarray((vec![2u16, 3, 2], &dg));
    let promoted_unsigned: Tensor<u16, _, _> = rt::floor_divide(&small_unsigned, &wide_unsigned);
    assert_eq!(host(&promoted_unsigned), vec![3u16, 2, 4]);
    assert_eq!(host(&rt::floor_divide(&small_unsigned, 0u16)), vec![0u16; 3]);

    let signed = rt::asarray((vec![0i64, -1, 1, 0], &dg));
    let unsigned = rt::asarray((vec![2u64, 0, 2, 0], &dg));
    let out: Tensor<f64, _, _> = rt::floor_divide(&signed, &unsigned);
    assert_f64_bits(&host(&out), &[0.0, f64::NEG_INFINITY, 0.0, f64::NAN], "i64/u64 tensor");
    let out: Tensor<f64, _, _> = rt::floor_divide(&unsigned, &signed);
    assert_f64_bits(&host(&out), &[f64::INFINITY, -0.0, 2.0, f64::NAN], "u64/i64 tensor");
    let out: Tensor<f64, _, _> = rt::floor_divide(&signed, 0u64);
    assert_f64_bits(&host(&out), &[f64::NAN, f64::NEG_INFINITY, f64::INFINITY, f64::NAN], "i64/u64 scalar right");
    let out: Tensor<f64, _, _> = rt::floor_divide(0u64, &signed);
    assert_f64_bits(&host(&out), &[f64::NAN, -0.0, 0.0, f64::NAN], "u64/i64 scalar left");
}

#[test]
fn regression_extrema_promotion_layout_orders() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let mut dg = DeviceCuda::new(0);
        let mut dc = DeviceCpuSerial::default();
        dg.set_default_order(order);
        dc.set_default_order(order);

        macro_rules! check_layout {
            ($a:expr, $b:expr, $ac:expr, $bc:expr, $name:expr) => {{
                let maximum: Tensor<f64, _, _> = rt::maximum($a, $b);
                let minimum: Tensor<f64, _, _> = rt::minimum($a, $b);
                let floor: Tensor<f64, _, _> = rt::floor_divide($a, $b);
                assert_eq!(host_flat!(maximum), host_flat!(rt::maximum($ac, $bc)), "{:?} maximum", $name);
                assert_eq!(host_flat!(minimum), host_flat!(rt::minimum($ac, $bc)), "{:?} minimum", $name);
                assert_eq!(host_flat!(floor), host_flat!(rt::floor_divide($ac, $bc)), "{:?} floor_divide", $name);
            }};
        }

        let av = (0..24).map(|i| i as i64 - 12).collect::<Vec<_>>();
        let bv = (0..24).map(|i| (i % 5) as f32 + 1.0).collect::<Vec<_>>();
        let a = rt::asarray((av.clone(), &dg)).into_shape([4, 6]);
        let b = rt::asarray((bv.clone(), &dg)).into_shape([4, 6]);
        let ac = rt::asarray((av.clone(), &dc)).into_shape([4, 6]);
        let bc = rt::asarray((bv, &dc)).into_shape([4, 6]);
        check_layout!(&a, &b, &ac, &bc, order);

        let a = a.into_permute_dims((1, 0));
        let b = b.into_permute_dims((1, 0));
        let ac = ac.into_permute_dims((1, 0));
        let bc = bc.into_permute_dims((1, 0));
        check_layout!(&a, &b, &ac, &bc, order);

        let a = rt::flip(&a, 1);
        let b = rt::flip(&b, 1);
        let ac = rt::flip(&ac, 1);
        let bc = rt::flip(&bc, 1);
        check_layout!(&a, &b, &ac, &bc, order);

        let a = rt::asarray((av.clone(), &dg)).into_shape([4, 6]);
        let b = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &dg)).into_shape([1, 6]);
        let ac = rt::asarray((av, &dc)).into_shape([4, 6]);
        let bc = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &dc)).into_shape([1, 6]);
        check_layout!(&a, &b, &ac, &bc, order);

        let a: Tensor<i64, _, _> = rt::zeros(([0, 3], &dg));
        let b: Tensor<f32, _, _> = rt::zeros(([0, 3], &dg));
        let ac: Tensor<i64, _, _> = rt::zeros(([0, 3], &dc));
        let bc: Tensor<f32, _, _> = rt::zeros(([0, 3], &dc));
        check_layout!(&a, &b, &ac, &bc, order);
    }
}

#[test]
fn regression_extrema_promotion_generic_layout_and_cache() {
    require_device!();
    let mut dg = DeviceCuda::new(0);
    let mut dc = DeviceCpuSerial::default();
    dg.set_default_order(RowMajor);
    dc.set_default_order(RowMajor);
    let av = (0..72).map(|i| i as i8 - 36).collect::<Vec<_>>();
    let bv = (0..72).map(|i| [1.0f32, 2.0, -2.0, 3.0, -3.0][i % 5]).collect::<Vec<_>>();
    // The planner unit test asserts Generic for these non-singleton reversed strides.
    let a = rt::asarray((av.clone(), &dg)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let b = rt::asarray((bv.clone(), &dg)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let ac = rt::asarray((av, &dc)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let bc = rt::asarray((bv, &dc)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    assert_eq!(host_flat!(rt::maximum(&a, &b)), host_flat!(rt::maximum(&ac, &bc)));
    assert_eq!(host_flat!(rt::minimum(&a, &b)), host_flat!(rt::minimum(&ac, &bc)));
    assert_eq!(host_flat!(rt::floor_divide(&a, &b)), host_flat!(rt::floor_divide(&ac, &bc)));
    assert_eq!(host_flat!(rt::maximum(&a, 2.5f64)), host_flat!(rt::maximum(&ac, 2.5f64)));
    assert_eq!(host_flat!(rt::minimum(2.5f64, &a)), host_flat!(rt::minimum(2.5f64, &ac)));
    assert_eq!(host_flat!(rt::floor_divide(&a, 1.5f64)), host_flat!(rt::floor_divide(&ac, 1.5f64)));
    assert_eq!(host_flat!(rt::floor_divide(7i64, &b)), host_flat!(rt::floor_divide(7i64, &bc)));

    let small =
        rt::asarray((vec![16_777_216.0f32; 72], &dg)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let large =
        rt::asarray((vec![16_777_217.0f64; 72], &dg)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let other =
        rt::asarray((vec![16_777_216.5f64; 72], &dg)).into_shape([2, 3, 2, 3, 2]).into_permute_dims((4, 3, 2, 1, 0));
    assert!(host_flat!(rt::maximum(&small, &other)).iter().all(|&x| x == 16_777_216.5));
    assert!(host_flat!(rt::maximum(&large, &other)).iter().all(|&x| x == 16_777_217.0));
    assert!(host_flat!(rt::floor_divide(&small, 1.5f64)).iter().all(|&x| x == 11_184_810.0));
    assert!(host_flat!(rt::floor_divide(&large, 1.5f64)).iter().all(|&x| x == 11_184_811.0));
    assert_eq!(host_flat!(rt::floor_divide(7i64, &small)), vec![0.0; 72]);
    assert_eq!(host_flat!(rt::floor_divide(&small, 7i64)), vec![2_396_745.0; 72]);
}

#[test]
fn new_ops_unary_semantics() {
    require_device!();
    let dc = DeviceCpuSerial::default();
    let dg = DeviceCuda::new(0);

    let data = vec![1.0f64, -2.0, f64::NAN, 3.5, -0.0, 2.5, f64::INFINITY, -f64::INFINITY];
    let vg = rt::asarray((data.clone(), &dg));
    let vc = rt::asarray((data.clone(), &dc));

    // sign: NaN->NaN, ±inf->±1, ±0->0
    let sg = host(&rt::sign(&vg));
    let sc = host(&rt::sign(&vc));
    for (x, y) in sg.iter().zip(&sc) {
        assert!((x.is_nan() && y.is_nan()) || x == y, "sign {x} vs {y}");
    }

    let absg = host(&rt::abs(&vg));
    let absc = host(&rt::abs(&vc));
    for (x, y) in absg.iter().zip(&absc) {
        assert!((x.is_nan() && y.is_nan()) || x == y, "abs {x} vs {y}");
    }
    for (xa, ya, name) in [
        (host(&rt::round(&vg)), host(&rt::round(&vc)), "round"),
        (host(&rt::floor(&vg)), host(&rt::floor(&vc)), "floor"),
        (host(&rt::ceil(&vg)), host(&rt::ceil(&vc)), "ceil"),
        (host(&rt::trunc(&vg)), host(&rt::trunc(&vc)), "trunc"),
        (host(&rt::square(&vg)), host(&rt::square(&vc)), "square"),
    ] {
        for (x, y) in xa.iter().zip(&ya) {
            assert!((x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(), "{name} {x} vs {y}");
        }
    }
    assert_eq!(host(&rt::is_nan(&vg)), host(&rt::is_nan(&vc)));
    assert_eq!(host(&rt::is_inf(&vg)), host(&rt::is_inf(&vc)));
    assert_eq!(host(&rt::is_finite(&vg)), host(&rt::is_finite(&vc)));
    assert_eq!(host(&rt::signbit(&vg)), host(&rt::signbit(&vc)));

    // ext_neg on unsigned (two's complement wrap)
    let ug = rt::asarray((vec![3u32, 0, 5], &dg));
    let uc = rt::asarray((vec![3u32, 0, 5], &dc));
    assert_eq!(host(&rt::ext_neg(&ug)), host(&rt::ext_neg(&uc)));

    // not on bool and i32
    let bg = rt::asarray((vec![true, false, true], &dg));
    let bc = rt::asarray((vec![true, false, true], &dc));
    assert_eq!(host(&rt::not(&bg)), host(&rt::not(&bc)));
    let ig = rt::asarray((vec![5i32, -1, 0], &dg));
    let ic = rt::asarray((vec![5i32, -1, 0], &dc));
    assert_eq!(host(&rt::not(&ig)), host(&rt::not(&ic)));

    // complex component ops
    use num::Complex;
    let cz: Vec<Complex<f64>> = (0..6).map(|i| Complex::new(i as f64 - 2.5, (i as f64 - 2.0) * 0.5)).collect();
    let zg = rt::asarray((cz.clone(), &dg));
    let zc = rt::asarray((cz.clone(), &dc));
    assert_eq!(host(&rt::real(&zg)), host(&rt::real(&zc)));
    assert_eq!(host(&rt::imag(&zg)), host(&rt::imag(&zc)));
    assert_eq!(host(&rt::conj(&zg)), host(&rt::conj(&zc)));
    let ag = host(&rt::abs(&zg));
    let ac = host(&rt::abs(&zc));
    for (x, y) in ag.iter().zip(&ac) {
        assert!((x - y).abs() < 1e-12, "cabs {x} vs {y}");
    }

    // complex sign (z/|z|, 0 -> 0) and complex pow: the template-header
    // definitions (previously wired but undefined — latent NVRTC failure)
    let sg = host(&rt::sign(&zg));
    let sc = host(&rt::sign(&zc));
    for (x, y) in sg.iter().zip(&sc) {
        let rel = (x - y).norm();
        assert!(rel < 1e-12, "csign {x} vs {y}");
    }
    let pw_g = host(&rt::pow(&zg, &zg));
    let pw_c = host(&rt::pow(&zc, &zc));
    for (x, y) in pw_g.iter().zip(&pw_c) {
        let scale = if x.norm() > 1.0 { x.norm() } else { 1.0 };
        assert!((x - y).norm() / scale < 1e-10, "cpow {x} vs {y}");
    }
    // complex round: declined at the tensor tier on CPU (ExtReal-only);
    // the device round_even path supports it but rt::round does not bind
    // for complex — nothing to compare against, skip.
}

#[test]
fn new_ops_complex_transcendentals() {
    require_device!();
    let dc = DeviceCpuSerial::default();
    let dg = DeviceCuda::new(0);
    use num::Complex;

    // quadrant grid + near-branch-cut points
    let cz: Vec<Complex<f64>> = (-6..6).map(|i| Complex::new(i as f64 * 0.7 - 0.3, i as f64 * -0.5 + 0.2)).collect();
    let zg = rt::asarray((cz.clone(), &dg));
    let zc = rt::asarray((cz.clone(), &dc));

    type CPairs = Vec<(&'static str, Vec<Complex<f64>>, Vec<Complex<f64>>)>;
    let pairs: CPairs = vec![
        ("sin", host(&rt::sin(&zg)), host(&rt::sin(&zc))),
        ("cos", host(&rt::cos(&zg)), host(&rt::cos(&zc))),
        ("tan", host(&rt::tan(&zg)), host(&rt::tan(&zc))),
        ("sinh", host(&rt::sinh(&zg)), host(&rt::sinh(&zc))),
        ("cosh", host(&rt::cosh(&zg)), host(&rt::cosh(&zc))),
        ("tanh", host(&rt::tanh(&zg)), host(&rt::tanh(&zc))),
        ("asinh", host(&rt::asinh(&zg)), host(&rt::asinh(&zc))),
        ("acosh", host(&rt::acosh(&zg)), host(&rt::acosh(&zc))),
        ("exp", host(&rt::exp(&zg)), host(&rt::exp(&zc))),
        ("expm1", host(&rt::expm1(&zg)), host(&rt::expm1(&zc))),
        ("log", host(&rt::log(&zg)), host(&rt::log(&zc))),
        ("log1p", host(&rt::log1p(&zg)), host(&rt::log1p(&zc))),
        ("log2", host(&rt::log2(&zg)), host(&rt::log2(&zc))),
        ("log10", host(&rt::log10(&zg)), host(&rt::log10(&zc))),
        ("sqrt", host(&rt::sqrt(&zg)), host(&rt::sqrt(&zc))),
        ("inv", host(&rt::inv(&zg)), host(&rt::inv(&zc))),
        ("atan", host(&rt::atan(&zg)), host(&rt::atan(&zc))),
    ];
    for (name, hg, hc) in pairs {
        // real transcendentals differ CPU(Rust libm) vs GPU(libdevice) at
        // ~1 ulp; complex formulas amplify to ~1e-12 relative on this grid
        let md: f64 = hg
            .iter()
            .zip(&hc)
            .map(|(x, y)| if x.norm() > 1.0 { (x - y).norm() / x.norm() } else { (x - y).norm() })
            .fold(0.0f64, f64::max);
        assert!(md < 1e-10, "c{name} max_rel_diff = {md:e}");
    }
}

#[test]
fn new_ops_layout_matrix() {
    require_device!();
    let dc = DeviceCpuSerial::default();
    let dg = DeviceCuda::new(0);

    // operand layout classes for binary ops (same logical shape [10,10,30]):
    // contiguous, transposed, axis-sliced (offset + non-full extent),
    // stepped slice, reversed (negative stride), broadcast
    let base = rt::arange((0.0f64, 3000.0, 1.0, &dg)).into_shape([10, 10, 30]);
    let basec = rt::arange((0.0f64, 3000.0, 1.0, &dc)).into_shape([10, 10, 30]);

    let va = base.view();
    let vac = basec.view();

    // contig + transposed: buffer [30,10,10] swapped on axes (0,2) views as
    // [10,10,30] - same shape as va, fully different strides
    let cube = rt::arange((0.0f64, 3000.0, 1.0, &dg)).into_shape([30, 10, 10]);
    let cubec = rt::arange((0.0f64, 3000.0, 1.0, &dc)).into_shape([30, 10, 10]);
    let cv = cube.view();
    let cvc = cubec.view();
    let cb = cv.swapaxes(0, 2);
    let cbc = cvc.swapaxes(0, 2);
    assert_eq!(host_nd(&rt::add(&va, &cb)), host_nd(&rt::add(&vac, &cbc)));

    // sliced operands: axis-2 windows with offset + partial extent
    // ([10,10,24] outputs, base strides differ between va and cb)
    let sa = va.i((.., .., 3..27));
    let sb = cb.i((.., .., 3..27));
    let sac = vac.i((.., .., 3..27));
    let sbc = cbc.i((.., .., 3..27));
    assert_eq!(host_nd(&rt::add(&sa, &sb)), host_nd(&rt::add(&sac, &sbc)));

    // stepped first operand + flipped (negative-stride) second operand,
    // both views of the same [10,10,30] shape
    let st = va.i((.., slice!(None, None, 2), ..));
    let stc = vac.i((.., slice!(None, None, 2), ..));
    let fl = rt::flip(&st, 2);
    let flc = rt::flip(&stc, 2);
    assert_eq!(host_nd(&rt::add(&st, &fl)), host_nd(&rt::add(&stc, &flc)));

    // broadcast row pattern: A[1,10,30-slice] + B[10,1]
    let row = va.i((5, .., 7..25));
    let pat = vac.i((5, .., 7..25));
    let bg = rt::asarray((vec![1.5f64, -2.0, 3.25, 0.5], &dg)).into_shape([4, 1]);
    let bcst = rt::asarray((vec![1.5f64, -2.0, 3.25, 0.5], &dc)).into_shape([4, 1]);
    // row is [10, 18]; broadcast bg [4,1] over trailing-slice rows
    let row4 = row.i((..4, ..));
    let pat4 = pat.i((..4, ..));
    let r = rt::add(&row4, &bg);
    let rc = rt::add(&pat4, &bcst);
    assert_eq!(host_nd(&r), host_nd(&rc));

    // where with tensor arms on strided layouts (all share [10,10,30];
    // the last operand is a transposed view of a [30,10,10] buffer)
    let cond = rt::arange((0, 3000, 1, &dg)).into_shape([10, 10, 30]);
    let condc = rt::arange((0, 3000, 1, &dc)).into_shape([10, 10, 30]);
    let cg = rt::ge(&cond, &rt::full(([10, 10, 30], 1500.0f64, &dg)));
    let cc = rt::ge(&condc, &rt::full(([10, 10, 30], 1500.0f64, &dc)));
    let posg: Tensor<f64, _, _> = rt::full(([30, 10, 10], 2.5f64, &dg));
    let posc: Tensor<f64, _, _> = rt::full(([30, 10, 10], 2.5f64, &dc));
    let negg: Tensor<f64, _, _> = rt::full(([30, 10, 10], -1.0f64, &dg));
    let negc: Tensor<f64, _, _> = rt::full(([30, 10, 10], -1.0f64, &dc));
    let pgv = posg.view();
    let pcv = posc.view();
    let ngv = negg.view();
    let ncv = negc.view();
    let pg = pgv.swapaxes(0, 2);
    let pc = pcv.swapaxes(0, 2);
    let ng = ngv.swapaxes(0, 2);
    let nc = ncv.swapaxes(0, 2);
    let wg = rt::r#where(&cg, &pg, &ng);
    let wc = rt::r#where(&cc, &pc, &nc);
    assert_eq!(host_nd(&wg), host_nd(&wc));

    // clip with scalar bounds on a transposed view
    let clipped = rt::clip(&cb, (-5.0, 12.5));
    let clippedc = rt::clip(&cbc, (-5.0, 12.5));
    assert_eq!(host_nd(&clipped), host_nd(&clippedc));
}

#[test]
fn new_ops_transpose_copy_tiled() {
    // the tiled 2-D transpose fast path (to_contig of an axis-swapped view,
    // and assign into a transposed view) vs CPU parity at and above the
    // 4096-element threshold, incl. non-multiple-of-32 margins. The read
    // direction reaches the tile when the swapped shape has cols >= rows;
    // the write direction reaches it for every shape.
    require_device!();
    let d = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    for (m, n) in [(64usize, 64usize), (65, 63), (63, 67), (128, 100), (2048, 3500)] {
        let base = rt::arange((0.0f64, (m * n) as f64, 1.0, &d)).into_shape([m, n]);
        let basec = rt::arange((0.0f64, (m * n) as f64, 1.0, &dc)).into_shape([m, n]);
        let bv = base.view();
        let bvc = basec.view();
        let bt = bv.swapaxes(0, 1);
        let btc = bvc.swapaxes(0, 1);
        // transposed-read direction (to_contig of a swapped view)
        let got = bt.to_contig(RowMajor).into_owned();
        let want = btc.to_contig(RowMajor).into_owned();
        assert_eq!(host_nd(&got), host_nd(&want), "T-read {m}x{n}");

        // transposed-write direction (assign into a swapped view)
        let mut dst: Tensor<f64, _, _> = rt::zeros(([n, m], &d));
        let dstv = dst.view_mut();
        let mut dtv = dstv.into_permute_dims((1, 0));
        dtv.assign(&base);
        let mut dstc: Tensor<f64, _, _> = rt::zeros(([n, m], &dc));
        let dstcv = dstc.view_mut();
        let mut dtvc = dstcv.into_permute_dims((1, 0));
        dtvc.assign(&basec);
        assert_eq!(host_nd(&dst), host_nd(&dstc), "T-write {m}x{n}");
    }

    // integer dtype rides the same tile kernel
    let mi = rt::arange((0i64, 128 * 128, 1, &d)).into_shape([128, 128]);
    let mic = rt::arange((0i64, 128 * 128, 1, &dc)).into_shape([128, 128]);
    let miv = mi.view();
    let micv = mic.view();
    let mit = miv.swapaxes(0, 1);
    let mitc = micv.swapaxes(0, 1);
    let got = mit.to_contig(RowMajor).into_owned();
    let want = mitc.to_contig(RowMajor).into_owned();
    let g = host_nd_i64(&got);
    let wnt = host_nd_i64(&want);
    assert_eq!(g, wnt, "i64 T-read");
}

fn host_nd_i64<D, B>(t: &Tensor<i64, B, D>) -> Vec<i64>
where
    D: DimAPI,
    B: DeviceAPI<i64> + DeviceToCpuAPI<i64> + DeviceCreationAnyAPI<i64> + OpAssignArbitaryAPI<i64, D, D>,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<i64>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

/// Component-wise complex comparison: both NaN, exact equality (covers
/// infinities), or relative closeness at `tol`.
fn assert_c64(name: &str, got: &[num::Complex<f64>], want: &[num::Complex<f64>], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let close = |x: f64, y: f64| (x.is_nan() && y.is_nan()) || x == y || (x - y).abs() <= tol * y.abs().max(1.0);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(close(a.re, b.re) && close(a.im, b.im), "{name}[{i}]: {a} vs {b}");
    }
}

/// Contiguous scalar/tensor compound assigns and both scalar `where` arms
/// exercise the ILP-4 looping entries (n spans several grid-stride groups).
#[test]
fn regression_launcher_geometry() {
    require_device!();
    let dc = DeviceCpuSerial::default();
    let dg = DeviceCuda::new(0);
    let n = 4097usize;

    macro_rules! check_assign {
        ($op:ident) => {{
            let mut g = rt::linspace((0.25, 9.75, n, &dg));
            let mut c = rt::linspace((0.25, 9.75, n, &dc));
            rt::$op(&mut g, 1.5f64);
            rt::$op(&mut c, 1.5f64);
            assert_eq!(host(&g), host(&c), stringify!($op));
        }};
    }
    check_assign!(add_assign);
    check_assign!(sub_assign);
    check_assign!(mul_assign);
    check_assign!(div_assign);
    check_assign!(rem_assign);

    macro_rules! check_iassign {
        ($op:ident) => {{
            let mut g = rt::arange((0i64, n as i64, 1, &dg));
            let mut c = rt::arange((0i64, n as i64, 1, &dc));
            rt::$op(&mut g, 3i64);
            rt::$op(&mut c, 3i64);
            assert_eq!(host(&g), host(&c), stringify!($op));
        }};
    }
    check_iassign!(bitand_assign);
    check_iassign!(bitor_assign);
    check_iassign!(bitxor_assign);
    check_iassign!(shl_assign);
    check_iassign!(shr_assign);

    // tensor-RHS compound assign, contiguous
    let rg = rt::linspace((0.5, 3.5, n, &dg));
    let rc = rt::linspace((0.5, 3.5, n, &dc));
    let mut g = rt::linspace((0.25, 9.75, n, &dg));
    let mut c = rt::linspace((0.25, 9.75, n, &dc));
    rt::add_assign(&mut g, &rg);
    rt::add_assign(&mut c, &rc);
    assert_eq!(host(&g), host(&c), "add_assign tensor");

    // where with a scalar arm on either side, contiguous
    let cond = rt::ge(&rt::arange((0i32, n as i32, 1, &dg)), &rt::full(([n], (n / 2) as i32, &dg)));
    let condc = rt::ge(&rt::arange((0i32, n as i32, 1, &dc)), &rt::full(([n], (n / 2) as i32, &dc)));
    let xg = rt::linspace((0.0, 1.0, n, &dg));
    let xc = rt::linspace((0.0, 1.0, n, &dc));
    assert_eq!(host(&rt::r#where(&cond, &xg, 2.5f64)), host(&rt::r#where(&condc, &xc, 2.5f64)), "where scalar-c");
    assert_eq!(host(&rt::r#where(&cond, 2.5f64, &xg)), host(&rt::r#where(&condc, 2.5f64, &xc)), "where scalar-b");
}

/// Rank-5 (Generic-plan) fill must reach the rank-generic kernel instead of
/// recursing through the planned path.
#[test]
fn regression_fill_generic_rank5() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let mut g = rt::arange((0.0f64, 32.0, 1.0, &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let mut c = rt::arange((0.0f64, 32.0, 1.0, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    g.fill(2.5);
    c.fill(2.5);
    assert_eq!(host_nd(&g), host_nd(&c), "rank-5 permuted fill");
    let g5: Tensor<f64, _, _> = rt::full(([2, 2, 2, 2, 2], 1.25, &dg));
    let c5: Tensor<f64, _, _> = rt::full(([2, 2, 2, 2, 2], 1.25, &dc));
    assert_eq!(host_nd(&g5), host_nd(&c5), "rank-5 full");
}

/// `where(cond, scalar, tensor)` with sliced / stepped / flipped conditions:
/// the inversion is in-kernel, so no offset-less scratch is written.
#[test]
fn regression_where_strided_condition() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let base_g = rt::arange((0i32, 4096i32, 1, &dg)).into_shape([64, 64]);
    let base_c = rt::arange((0i32, 4096i32, 1, &dc)).into_shape([64, 64]);
    let cond_g = rt::ge(&base_g, &rt::full(([64, 64], 2048i32, &dg)));
    let cond_c = rt::ge(&base_c, &rt::full(([64, 64], 2048i32, &dc)));

    // offset window [64, 61]
    let y_g = rt::linspace((0.0f64, 1.0, 64 * 61, &dg)).into_shape([64, 61]);
    let y_c = rt::linspace((0.0f64, 1.0, 64 * 61, &dc)).into_shape([64, 61]);
    let cgv = cond_g.view();
    let ccv = cond_c.view();
    let cgs = cgv.i((.., 3..));
    let ccs = ccv.i((.., 3..));
    assert_eq!(host_nd(&rt::r#where(&cgs, 7.5f64, &y_g)), host_nd(&rt::r#where(&ccs, 7.5f64, &y_c)), "sliced cond");

    // stepped condition [64, 32]
    let y2_g = rt::linspace((0.0f64, 1.0, 64 * 32, &dg)).into_shape([64, 32]);
    let y2_c = rt::linspace((0.0f64, 1.0, 64 * 32, &dc)).into_shape([64, 32]);
    let cg_step = cgv.i((.., slice!(None, None, 2)));
    let cc_step = ccv.i((.., slice!(None, None, 2)));
    assert_eq!(
        host_nd(&rt::r#where(&cg_step, 7.5f64, &y2_g)),
        host_nd(&rt::r#where(&cc_step, 7.5f64, &y2_c)),
        "stepped cond"
    );

    // negative-stride condition [64, 64]
    let fl_g = rt::flip(&cond_g, 1);
    let fl_c = rt::flip(&cond_c, 1);
    let y3_g = rt::linspace((0.0f64, 1.0, 64 * 64, &dg)).into_shape([64, 64]);
    let y3_c = rt::linspace((0.0f64, 1.0, 64 * 64, &dc)).into_shape([64, 64]);
    assert_eq!(
        host_nd(&rt::r#where(&fl_g, 7.5f64, &y3_g)),
        host_nd(&rt::r#where(&fl_c, 7.5f64, &y3_c)),
        "flipped cond"
    );

    // scalar on the other arm (inverted condition) over the flipped condition
    assert_eq!(
        host_nd(&rt::r#where(&fl_g, &y3_g, 7.5f64)),
        host_nd(&rt::r#where(&fl_c, &y3_c, 7.5f64)),
        "flipped cond, scalar b"
    );
}

/// Clip NaN propagation, integer bounds, tensor bounds, `None`, and f32
/// literal inference.
#[test]
fn regression_clip_paths() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // an input NaN survives non-NaN scalar bounds
    let data = vec![f64::NAN, -1.0, 0.5, 2.0];
    let g = rt::asarray((data.clone(), &dg));
    let c = rt::asarray((data.clone(), &dc));
    let hg: Vec<f64> = host(&rt::clip(&g, (0.0, 1.0)));
    let hc: Vec<f64> = host(&rt::clip(&c, (0.0, 1.0)));
    for (x, y) in hg.iter().zip(&hc) {
        assert!((x.is_nan() && y.is_nan()) || x == y, "clip nan: {x} vs {y}");
    }

    // integer scalar bounds
    let ig = rt::asarray((vec![1i64, 5, 9, -4], &dg));
    let ic = rt::asarray((vec![1i64, 5, 9, -4], &dc));
    assert_eq!(host(&rt::clip(&ig, (2i64, 5i64))), host(&rt::clip(&ic, (2i64, 5i64))), "int scalar clip");

    // integer tensor bound + `None`
    let lo = rt::asarray((vec![0i32, 3, 8, 0], &dg));
    let loc = rt::asarray((vec![0i32, 3, 8, 0], &dc));
    let xg = rt::asarray((vec![5i32, 1, 10, -2], &dg));
    let xc = rt::asarray((vec![5i32, 1, 10, -2], &dc));
    assert_eq!(host(&rt::clip(&xg, (&lo, None))), host(&rt::clip(&xc, (&loc, None))), "int tensor clip");

    // Unsuffixed bounds are f64 on every backend: both sides promote f32 to f64.
    let fg: Tensor<f32, _, _> = rt::asarray((vec![1.0f32, 2.0, 3.0], &dg));
    let fc: Tensor<f32, _, _> = rt::asarray((vec![1.0f32, 2.0, 3.0], &dc));
    let hg: Vec<f64> = host(&rt::clip(&fg, (0.0, 1.0)));
    let hc: Vec<f64> = host(&rt::clip(&fc, (0.0, 1.0)));
    assert_eq!(hg, hc, "f32 clip");
}

/// Mixed where casts both selected arms, including scalar/inverted and generic paths.
#[test]
fn regression_where_promotion_paths() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let cond = rt::asarray((vec![true, false, true], &dg));
    let condc = rt::asarray((vec![true, false, true], &dc));
    let x = rt::asarray((vec![1.0f32, 2.0, 3.0], &dg));
    let y = rt::asarray((vec![10.0f64, 20.0, 30.0], &dg));
    let expected = vec![1.0f64, 20.0, 3.0];
    assert_eq!(host(&rt::r#where(&cond, &x, &y)), expected);
    assert_eq!(host(&rt::r#where(&cond, &x, 16_777_217.0f64)), vec![1.0, 16_777_217.0, 3.0]);
    assert_eq!(host(&rt::r#where(&cond, 16_777_217.0f64, &x)), vec![16_777_217.0, 2.0, 16_777_217.0]);
    let c0 = rt::from_scalar(true, &dg);
    let x0 = rt::from_scalar(16_777_217.0f32, &dg);
    let y0 = rt::from_scalar(1.0f64, &dg);
    let mixed0: Vec<f64> = host(&rt::r#where(&c0, &x0, &y0).into_shape([1]));
    assert_eq!(mixed0, vec![16_777_216.0]);

    // Permuted rank five (32 elements) plans Generic, so the rank-generic
    // tensor/scalar/inverted kernels actually launch.
    let cv = (0..32).map(|i| i % 3 != 0).collect::<Vec<_>>();
    let xv = (0..32).map(|i| (i + 1) as f32).collect::<Vec<_>>();
    let yv = (0..32).map(|i| 1000.0 + i as f64).collect::<Vec<_>>();
    let g5 = rt::asarray((cv.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gx5 = rt::asarray((xv.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gy5 = rt::asarray((yv.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let g5c = rt::asarray((cv, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gx5c = rt::asarray((xv, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gy5c = rt::asarray((yv, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let want_t = host_flat!(rt::r#where(&g5c, &gx5c, &gy5c));
    assert_eq!(host_flat!(rt::r#where(&g5, &gx5, &gy5)), want_t);
    let want_s = host_flat!(rt::r#where(&g5c, &gx5c, 16_777_217.0f64));
    assert_eq!(host_flat!(rt::r#where(&g5, &gx5, 16_777_217.0f64)), want_s);
    let want_i = host_flat!(rt::r#where(&g5c, 16_777_217.0f64, &gx5c));
    assert_eq!(host_flat!(rt::r#where(&g5, 16_777_217.0f64, &gx5)), want_i);

    // Generic bool x bool and bool x int arms exercise the in-kernel casts.
    let bv1 = (0..32).map(|i| i % 2 == 0).collect::<Vec<_>>();
    let bv2 = (0..32).map(|i| i % 3 == 0).collect::<Vec<_>>();
    let nv = (0..32).map(|i| i - 16).collect::<Vec<_>>();
    let gb1 = rt::asarray((bv1.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gb2 = rt::asarray((bv2.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gn = rt::asarray((nv.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gb1c = rt::asarray((bv1, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gb2c = rt::asarray((bv2, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gnc = rt::asarray((nv, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let want_bb = host_flat!(rt::r#where(&g5c, &gb1c, &gb2c));
    assert_eq!(host_flat!(rt::r#where(&g5, &gb1, &gb2)), want_bb, "generic where bool x bool");
    let want_bi = host_flat!(rt::r#where(&g5c, &gb1c, &gnc));
    assert_eq!(host_flat!(rt::r#where(&g5, &gb1, &gn)), want_bi, "generic where bool x int");
    let want_ib = host_flat!(rt::r#where(&g5c, &gnc, &gb1c));
    assert_eq!(host_flat!(rt::r#where(&g5, &gn, &gb1)), want_ib, "generic where int x bool");

    use num::Complex;
    let z = rt::asarray((vec![Complex::new(1.0f32, 2.0), Complex::new(3.0, 4.0)], &dg));
    let w = rt::asarray((vec![Complex::new(5.0f64, 6.0), Complex::new(7.0, 8.0)], &dg));
    let c2 = rt::asarray((vec![true, false], &dg));
    let expected = vec![Complex::new(1.0, 2.0), Complex::new(7.0, 8.0)];
    assert_eq!(host(&rt::r#where(&c2, &z, &w)), expected);
    assert_eq!(host(&rt::r#where(&c2, &z, Complex::new(7.0, 8.0))), expected);
    assert_eq!(host(&rt::r#where(&c2, Complex::new(5.0, 6.0), &z)), vec![
        Complex::new(5.0, 6.0),
        Complex::new(3.0, 4.0)
    ]);

    let b = rt::asarray((vec![true, false, true], &dg));
    let n = rt::asarray((vec![2i32, 3, 4], &dg));
    assert_eq!(host(&rt::r#where(&cond, &b, &n)), vec![1i32, 3, 1]);
    assert_eq!(host(&rt::r#where(&cond, &n, &b)), vec![2i32, 0, 4]);

    // bool x bool: output bool, second arm selected on false positions.
    let bb1 = rt::asarray((vec![true, false, true], &dg));
    let bb2 = rt::asarray((vec![false, true, false], &dg));
    let bb1c = rt::asarray((vec![true, false, true], &dc));
    let bb2c = rt::asarray((vec![false, true, false], &dc));
    assert_eq!(host(&rt::r#where(&cond, &bb1, &bb2)), vec![true, true, true]);
    assert_eq!(host(&rt::r#where(&condc, &bb1c, &bb2c)), vec![true, true, true]);
    assert_eq!(host(&rt::r#where(&cond, &bb2, &bb1)), vec![false, false, false]);
    assert_eq!(host(&rt::r#where(&condc, &bb2c, &bb1c)), vec![false, false, false]);

    use half::f16;
    let h = rt::asarray((vec![f16::from_f32(1.5), f16::from_f32(-2.0), f16::from_f32(3.0)], &dg));
    let hcond = rt::asarray((vec![true, false, true], &dg));
    let hbool = rt::asarray((vec![true, true, false], &dg));
    assert_eq!(host(&rt::r#where(&hcond, &h, &hbool)), vec![
        f16::from_f32(1.5),
        f16::from_f32(1.0),
        f16::from_f32(3.0)
    ]);
    let hcond2 = rt::asarray((vec![true, false, true], &dg));
    assert_eq!(host(&rt::r#where(&hcond2, &h, &h)), host(&h));

    // Half scalar arms (normal and inverted) for f16 and bf16; a bool
    // tensor may hold the other tensor role (promoted to the half width).
    let hs = f16::from_f32(0.5);
    assert_eq!(host(&rt::r#where(&hcond, &h, hs)), vec![f16::from_f32(1.5), hs, f16::from_f32(3.0)]);
    assert_eq!(host(&rt::r#where(&hcond, hs, &h)), vec![hs, f16::from_f32(-2.0), hs]);
    assert_eq!(host(&rt::r#where(&hcond, &hbool, hs)), vec![f16::from_f32(1.0), hs, f16::from_f32(0.0)]);
    assert_eq!(host(&rt::r#where(&hcond, hs, &hbool)), vec![hs, f16::from_f32(1.0), hs]);
    let b = rt::asarray((vec![half::bf16::from_f32(1.5), half::bf16::from_f32(-2.0), half::bf16::from_f32(3.0)], &dg));
    let bs = half::bf16::from_f32(0.5);
    assert_eq!(host(&rt::r#where(&hcond, &b, bs)), vec![half::bf16::from_f32(1.5), bs, half::bf16::from_f32(3.0)]);
    assert_eq!(host(&rt::r#where(&hcond, bs, &b)), vec![bs, half::bf16::from_f32(-2.0), bs]);
    assert_eq!(host(&rt::r#where(&hcond, &hbool, bs)), vec![half::bf16::from_f32(1.0), bs, half::bf16::from_f32(0.0)]);
    assert_eq!(host(&rt::r#where(&hcond, bs, &hbool)), vec![bs, half::bf16::from_f32(1.0), bs]);
}

/// Every clip method carries distinct TA/TB/TC and exact-width scalar arguments.
#[test]
fn regression_clip_promotion_methods() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let x = rt::asarray((vec![-2i8, 1, 7], &dg));
    let lo = rt::asarray((vec![0u16, 2, 4], &dg));
    let hi = rt::asarray((vec![3.0f32, 2.5, 6.0], &dg));
    assert_eq!(host(&rt::clip(&x, (&lo, &hi))), vec![0.0f64, 2.0, 6.0]);
    assert_eq!(host(&rt::clip(&x, (&lo, 5.0f32))), vec![0.0f64, 2.0, 5.0]);
    assert_eq!(host(&rt::clip(&x, (1u16, &hi))), vec![1.0f64, 1.0, 6.0]);
    assert_eq!(host(&rt::clip(&x, (1u16, 5.0f32))), vec![1.0f64, 1.0, 5.0]);
    assert_eq!(host(&rt::clip(&x, (&lo, None))), vec![0i32, 2, 7]);
    assert_eq!(host(&rt::clip(&x, (None, &hi))), vec![-2.0f32, 1.0, 6.0]);
    assert_eq!(host(&rt::clip(&x, (1u16, None))), vec![1i32, 1, 7]);
    assert_eq!(host(&rt::clip(&x, (None, 5.0f32))), vec![-2.0f32, 1.0, 5.0]);
    let x0 = rt::from_scalar(-2i8, &dg);
    let lo0 = rt::from_scalar(0u16, &dg);
    let hi0 = rt::from_scalar(3.0f32, &dg);
    let clip0: Vec<f64> = host(&rt::clip(&x0, (&lo0, &hi0)).into_shape([1]));
    assert_eq!(clip0, vec![0.0]);

    // Generic clip (permuted rank five, 32 elements) over every bound method.
    let xs: Vec<i8> = (0..32).map(|i| i as i8 - 16).collect();
    let los: Vec<u16> = (0..32).map(|i| ((i * 2) % 8) as u16).collect();
    let his: Vec<f32> = (0..32).map(|i| ((i % 8) as f32) * 1.5 + 1.0).collect();
    let gx = rt::asarray((xs.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let glo = rt::asarray((los.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let ghi = rt::asarray((his.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let gc = rt::asarray((xs, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let glc = rt::asarray((los, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let ghc = rt::asarray((his, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    assert_eq!(host_flat!(rt::clip(&gx, (&glo, &ghi))), host_flat!(rt::clip(&gc, (&glc, &ghc))));
    assert_eq!(host_flat!(rt::clip(&gx, (&glo, 5.0f32))), host_flat!(rt::clip(&gc, (&glc, 5.0f32))));
    assert_eq!(host_flat!(rt::clip(&gx, (1u16, &ghi))), host_flat!(rt::clip(&gc, (1u16, &ghc))));
    assert_eq!(host_flat!(rt::clip(&gx, (1u16, 5.0f32))), host_flat!(rt::clip(&gc, (1u16, 5.0f32))));
    assert_eq!(host_flat!(rt::clip(&gx, (&glo, None))), host_flat!(rt::clip(&gc, (&glc, None))));
    assert_eq!(host_flat!(rt::clip(&gx, (None, &ghi))), host_flat!(rt::clip(&gc, (None, &ghc))));
    assert_eq!(host_flat!(rt::clip(&gx, (1u16, None))), host_flat!(rt::clip(&gc, (1u16, None))));
    assert_eq!(host_flat!(rt::clip(&gx, (None, 5.0f32))), host_flat!(rt::clip(&gc, (None, 5.0f32))));
    assert_eq!(
        host_flat!(rt::clip(&gx, (None::<i8>, None::<i8>))),
        host_flat!(rt::clip(&gc, (None::<i8>, None::<i8>)))
    );

    // Bool bounds are one byte in both tensor and scalar parameter slots.
    let f = rt::asarray((vec![0.0f32, 0.5, 2.0], &dg));
    let bt = rt::asarray((vec![false, true, true], &dg));
    let bf = rt::asarray((vec![true, false, true], &dg));
    assert_eq!(host(&rt::clip(&f, (&bt, &bf))), vec![0.0f32, 0.0, 1.0]);
    assert_eq!(host(&rt::clip(&f, (false, 1.0f32))), vec![0.0f32, 0.5, 1.0]);
    assert_eq!(host(&rt::clip(&f, (true, None))), vec![1.0f32, 1.0, 2.0]);
    assert_eq!(host(&rt::clip(&f, (None, false))), vec![0.0f32; 3]);
    let f5 = f.into_shape([1, 1, 1, 1, 3]);
    assert_eq!(host(&rt::clip(&f5, (false, 1.0f32)).into_shape([3])), vec![0.0f32, 0.5, 1.0]);

    // Bool input with numeric bounds: bool promotes to the numeric output
    // before the bounds apply.
    let b_in = rt::asarray((vec![true, false, true, false], &dg));
    assert_eq!(host(&rt::clip(&b_in, (0.5, 2.0))), vec![1.0f64, 0.5, 1.0, 0.5]);
    let num_lo = rt::asarray((vec![0.25f64, 0.75, 0.5, 1.0], &dg));
    assert_eq!(host(&rt::clip(&b_in, (&num_lo, None))), vec![1.0f64, 0.75, 1.0, 1.0]);
}

/// Left-associated promotion, cache role/type separation, and layout edge cases.
#[test]
fn regression_clip_promotion_sequential() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let x = rt::asarray((vec![1i8, -2, 7], &dg));
    let u = rt::asarray((vec![2u16, 3, 4], &dg));
    let f = rt::asarray((vec![2.5f32, 2.0, 6.0], &dg));
    // (i8, u16, f32) is f64, while (i8, f32, u16) is f32.
    let left = clip_i8_u16_f32(&x, &u, &f);
    let reversed = clip_i8_f32_u16(&x, &f, &u);
    assert_eq!(left, vec![2.0, 2.0, 6.0]);
    assert_eq!(reversed, vec![2.0, 2.0, 4.0]);

    // Same TD/TB/TC, different TA: the second call must not reuse f32's kernel.
    let small = rt::asarray((vec![16_777_217.0f32], &dg));
    let large = rt::asarray((vec![16_777_217.0f64], &dg));
    let l = rt::asarray((vec![0i8], &dg));
    let h = rt::asarray((vec![20_000_000.0f64], &dg));
    let a: Vec<f64> = host(&rt::clip(&small, (&l, &h)));
    let b: Vec<f64> = host(&rt::clip(&large, (&l, &h)));
    assert_eq!(a, vec![16_777_216.0]);
    assert_eq!(b, vec![16_777_217.0]);

    let zero = rt::asarray((vec![1.0f32], &dg));
    let values = rt::asarray((vec![0.0f64, 2.0], &dg));
    let r = rt::clip(&values, (&zero, 3.0f32));
    assert_eq!(host(&r), vec![1.0, 2.0]);
    let rev = rt::asarray((vec![3.0f64, 2.0, 1.0], &dg));
    let neg = rev.i((slice!(None, None, -1),));
    assert_eq!(host(&rt::clip(&neg, (0u16, 4.0f32))), vec![1.0, 2.0, 3.0]);
    let empty = rt::asarray((Vec::<f32>::new(), &dg));
    assert!(host(&rt::clip(&empty, (false, 1.0f64))).is_empty());
}

fn clip_i8_u16_f32(
    x: &Tensor<i8, DeviceCuda, IxD>,
    u: &Tensor<u16, DeviceCuda, IxD>,
    f: &Tensor<f32, DeviceCuda, IxD>,
) -> Vec<f64> {
    host(&rt::clip(x, (u, f)))
}

fn clip_i8_f32_u16(
    x: &Tensor<i8, DeviceCuda, IxD>,
    f: &Tensor<f32, DeviceCuda, IxD>,
    u: &Tensor<u16, DeviceCuda, IxD>,
) -> Vec<f32> {
    host(&rt::clip(x, (f, u)))
}

/// Clip preserves NaN payloads on same-width paths and second-operand signed-zero ties in every
/// operand; a NaN widened from f32 to f64 is only required to stay NaN.
#[test]
fn regression_clip_promotion_nan_zero_bits() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let nan = f32::from_bits(0x7fc12345);
    let x = rt::asarray((vec![nan], &dg));
    let xc = rt::asarray((vec![nan], &dc));
    let one = rt::asarray((vec![1.0f64], &dg));
    let onec = rt::asarray((vec![1.0f64], &dc));
    let lo_nan = rt::asarray((vec![nan], &dg));
    let lo_nan_c = rt::asarray((vec![nan], &dc));
    assert_eq!(host(&rt::clip(&x, (0.0f32, 1.0f32)))[0].to_bits(), host(&rt::clip(&xc, (0.0f32, 1.0f32)))[0].to_bits());
    assert!(host(&rt::clip(&one, (&lo_nan, 2.0f32)))[0].is_nan(), "f64 clip with f32 NaN lo bound");
    assert!(host(&rt::clip(&onec, (&lo_nan_c, 2.0f32)))[0].is_nan(), "f64 CPU clip with f32 NaN lo bound");
    assert!(host(&rt::clip(&one, (0.0f32, nan)))[0].is_nan(), "f64 clip with f32 NaN hi bound");
    assert!(host(&rt::clip(&onec, (0.0f32, nan)))[0].is_nan(), "f64 CPU clip with f32 NaN hi bound");

    for (a, b) in [(0.0f64, -0.0f64), (-0.0f64, 0.0f64)] {
        let v = rt::asarray((vec![a], &dg));
        let vc = rt::asarray((vec![a], &dc));
        let r = host(&rt::clip(&v, (b, 1.0f32)))[0].to_bits();
        let rc = host(&rt::clip(&vc, (b, 1.0f32)))[0].to_bits();
        assert_eq!(r, rc);
        assert_eq!(r, b.to_bits(), "max must choose the second operand on a zero tie");
    }
    for (a, b) in [(0.0f64, -0.0f64), (-0.0f64, 0.0f64)] {
        let v = rt::asarray((vec![a], &dg));
        let vc = rt::asarray((vec![a], &dc));
        assert_eq!(host(&rt::clip(&v, (-1.0f32, b)))[0].to_bits(), b.to_bits());
        assert_eq!(host(&rt::clip(&vc, (-1.0f32, b)))[0].to_bits(), b.to_bits());
    }
    // Sequential min(max(x, lo), hi): lo > hi produces hi, not lo.
    assert_eq!(host(&rt::clip(&rt::asarray((vec![0.0f64], &dg)), (5u16, 2.0f32))), vec![2.0f64]);
}

/// `isize`/`usize` cells promote like their alias widths and keep their
/// `long long`/`unsigned long long` kernel signatures across where, clip, and pow.
#[test]
fn regression_isize_usize_promotion() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let cond = rt::asarray((vec![true, false, true], &dg));
    let condc = rt::asarray((vec![true, false, true], &dc));

    // where: i64 x isize -> isize, u64 x usize -> usize, both arm orders.
    let i64g = rt::asarray((vec![1i64, 2, 3], &dg));
    let i64c = rt::asarray((vec![1i64, 2, 3], &dc));
    let isg = rt::asarray((vec![10isize, 20, 30], &dg));
    let isc = rt::asarray((vec![10isize, 20, 30], &dc));
    let w: Tensor<isize, _, _> = rt::r#where(&cond, &i64g, &isg);
    let wc: Tensor<isize, _, _> = rt::r#where(&condc, &i64c, &isc);
    assert_eq!(host(&w), host(&wc), "where i64 x isize");
    assert_eq!(host(&w), vec![1isize, 20, 3]);
    let w: Tensor<isize, _, _> = rt::r#where(&cond, &isg, &i64g);
    let wc: Tensor<isize, _, _> = rt::r#where(&condc, &isc, &i64c);
    assert_eq!(host(&w), host(&wc), "where isize x i64");
    assert_eq!(host(&w), vec![10isize, 2, 30]);

    let u64g = rt::asarray((vec![1u64, 2, 3], &dg));
    let u64c = rt::asarray((vec![1u64, 2, 3], &dc));
    let usg = rt::asarray((vec![10usize, 20, 30], &dg));
    let usc = rt::asarray((vec![10usize, 20, 30], &dc));
    let w: Tensor<usize, _, _> = rt::r#where(&cond, &u64g, &usg);
    let wc: Tensor<usize, _, _> = rt::r#where(&condc, &u64c, &usc);
    assert_eq!(host(&w), host(&wc), "where u64 x usize");
    assert_eq!(host(&w), vec![1usize, 20, 3]);
    let w: Tensor<usize, _, _> = rt::r#where(&cond, &usg, &u64g);
    let wc: Tensor<usize, _, _> = rt::r#where(&condc, &usc, &u64c);
    assert_eq!(host(&w), host(&wc), "where usize x u64");
    assert_eq!(host(&w), vec![10usize, 2, 30]);

    // clip: alias-width bound tensors and scalars.
    let xg = rt::asarray((vec![-5isize, 5, 15], &dg));
    let xc = rt::asarray((vec![-5isize, 5, 15], &dc));
    let lo = rt::asarray((vec![0i64, 2, 4], &dg));
    let loc = rt::asarray((vec![0i64, 2, 4], &dc));
    let c: Tensor<isize, _, _> = rt::clip(&xg, (&lo, 10i64));
    let cc: Tensor<isize, _, _> = rt::clip(&xc, (&loc, 10i64));
    assert_eq!(host(&c), host(&cc), "clip isize with i64/isize bounds");
    assert_eq!(host(&c), vec![0isize, 5, 10]);
    let c: Tensor<isize, _, _> = rt::clip(&i64g, (&isg, 10i64));
    let cc: Tensor<isize, _, _> = rt::clip(&i64c, (&isc, 10i64));
    assert_eq!(host(&c), host(&cc), "clip i64 with isize tensor bound");
    assert_eq!(host(&c), vec![10isize, 10, 10]);

    let uxg = rt::asarray((vec![3usize, 8, 20], &dg));
    let uxc = rt::asarray((vec![3usize, 8, 20], &dc));
    let ulo = rt::asarray((vec![4u64, 1, 10], &dg));
    let uloc = rt::asarray((vec![4u64, 1, 10], &dc));
    let c: Tensor<usize, _, _> = rt::clip(&uxg, (&ulo, 10u64));
    let cc: Tensor<usize, _, _> = rt::clip(&uxc, (&uloc, 10u64));
    assert_eq!(host(&c), host(&cc), "clip usize with u64/usize bounds");
    assert_eq!(host(&c), vec![4usize, 8, 10]);
    let c: Tensor<usize, _, _> = rt::clip(&u64g, (&usg, 10u64));
    let cc: Tensor<usize, _, _> = rt::clip(&u64c, (&usc, 10u64));
    assert_eq!(host(&c), host(&cc), "clip u64 with usize tensor bound");
    assert_eq!(host(&c), vec![10usize, 10, 10]);

    // pow: alias-width integer outputs, scalar forms, and signed exponent checks.
    let ibase = rt::asarray((vec![2isize, 3, 4], &dg));
    let ibasec = rt::asarray((vec![2isize, 3, 4], &dc));
    let iexp = rt::asarray((vec![3i64, 2, 1], &dg));
    let iexpc = rt::asarray((vec![3i64, 2, 1], &dc));
    let p: Tensor<isize, _, _> = rt::pow(&ibase, &iexp);
    let pc: Tensor<isize, _, _> = rt::pow(&ibasec, &iexpc);
    assert_eq!(host(&p), host(&pc), "pow isize x i64");
    assert_eq!(host(&p), vec![8isize, 9, 4]);

    let ub = rt::asarray((vec![2usize, 3, 4], &dg));
    let ubc = rt::asarray((vec![2usize, 3, 4], &dc));
    let ue = rt::asarray((vec![3u64, 2, 1], &dg));
    let uec = rt::asarray((vec![3u64, 2, 1], &dc));
    let p: Tensor<usize, _, _> = rt::pow(&ub, &ue);
    let pc: Tensor<usize, _, _> = rt::pow(&ubc, &uec);
    assert_eq!(host(&p), host(&pc), "pow usize x u64");
    assert_eq!(host(&p), vec![8usize, 9, 4]);

    let p: Tensor<isize, _, _> = rt::pow(&ibase, 2isize);
    let pc: Tensor<isize, _, _> = rt::pow(&ibasec, 2isize);
    assert_eq!(host(&p), host(&pc), "pow isize scalar exponent");
    assert_eq!(host(&p), vec![4isize, 9, 16]);

    let is_exp = rt::asarray((vec![3isize, 2, 1], &dg));
    let is_expc = rt::asarray((vec![3isize, 2, 1], &dc));
    let p: Tensor<isize, _, _> = rt::pow(&ibase, &is_exp);
    let pc: Tensor<isize, _, _> = rt::pow(&ibasec, &is_expc);
    assert_eq!(host(&p), host(&pc), "pow isize x isize tensor exponent");
    assert_eq!(host(&p), vec![8isize, 9, 4]);

    let p: Tensor<isize, _, _> = rt::pow(2i64, &is_exp);
    let pc: Tensor<isize, _, _> = rt::pow(2i64, &is_expc);
    assert_eq!(host(&p), host(&pc), "pow i64 scalar base x isize exponent");
    assert_eq!(host(&p), vec![8isize, 4, 2]);

    let us_exp = rt::asarray((vec![3usize, 2, 1], &dg));
    let us_expc = rt::asarray((vec![3usize, 2, 1], &dc));
    let p: Tensor<usize, _, _> = rt::pow(&ub, &us_exp);
    let pc: Tensor<usize, _, _> = rt::pow(&ubc, &us_expc);
    assert_eq!(host(&p), host(&pc), "pow usize x usize tensor exponent");
    assert_eq!(host(&p), vec![8usize, 9, 4]);

    let p: Tensor<usize, _, _> = rt::pow(&ub, 2usize);
    let pc: Tensor<usize, _, _> = rt::pow(&ubc, 2usize);
    assert_eq!(host(&p), host(&pc), "pow usize scalar exponent");
    assert_eq!(host(&p), vec![4usize, 9, 16]);

    let neg_is = rt::asarray((vec![-1isize, 2, 1], &dg));
    let neg_i64 = rt::asarray((vec![-1i64, 2, 1], &dg));
    assert!(rt::pow_f(&ibase, &neg_is).is_err(), "isize tensor exponent must reject negatives");
    assert!(rt::pow_f(&ibase, &neg_i64).is_err(), "isize base with i64 tensor exponent must reject negatives");
    assert!(rt::pow_f(&ibase, -1i64).is_err(), "isize base with i64 scalar exponent must reject negatives");
    assert!(rt::pow_f(2i64, &neg_is).is_err(), "i64 base with isize exponent must reject negatives");
}

/// f32/c32 query unaries and f32 `sign`/`abs` (the f-suffixed NVRTC names do
/// not exist).
#[test]
fn regression_query_and_unary_f32() {
    require_device!();
    use num::Complex;
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let data = vec![1.0f32, -2.0, f32::NAN, f32::INFINITY, -f32::INFINITY, -0.0];
    let g = rt::asarray((data.clone(), &dg));
    let c = rt::asarray((data.clone(), &dc));
    assert_eq!(host(&rt::is_nan(&g)), host(&rt::is_nan(&c)), "f32 is_nan");
    assert_eq!(host(&rt::is_inf(&g)), host(&rt::is_inf(&c)), "f32 is_inf");
    assert_eq!(host(&rt::is_finite(&g)), host(&rt::is_finite(&c)), "f32 is_finite");
    for (x, y) in host(&rt::sign(&g)).iter().zip(&host(&rt::sign(&c))) {
        assert!((x.is_nan() && y.is_nan()) || x == y, "f32 sign {x} vs {y}");
    }
    for (x, y) in host(&rt::abs(&g)).iter().zip(&host(&rt::abs(&c))) {
        assert!((x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(), "f32 abs {x} vs {y}");
    }

    let z: Vec<Complex<f32>> =
        vec![Complex::new(1.0, 2.0), Complex::new(f32::NAN, 0.0), Complex::new(f32::INFINITY, 1.0)];
    let zg = rt::asarray((z.clone(), &dg));
    let zc = rt::asarray((z.clone(), &dc));
    assert_eq!(host(&rt::is_nan(&zg)), host(&rt::is_nan(&zc)), "c32 is_nan");
    assert_eq!(host(&rt::is_inf(&zg)), host(&rt::is_inf(&zc)), "c32 is_inf");
    assert_eq!(host(&rt::is_finite(&zg)), host(&rt::is_finite(&zc)), "c32 is_finite");
}

/// `expm1`/`log1p` at small arguments (real and complex) must not cancel.
#[test]
fn regression_expm1_log1p_small_args() {
    require_device!();
    use num::Complex;
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let x = vec![1e-16f64, -1e-16, 1e-8, -1e-8, 0.0];
    let g = rt::asarray((x.clone(), &dg));
    let c = rt::asarray((x.clone(), &dc));
    let close = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-15 * b.abs().max(1e-300);
    for (a, b) in host(&rt::expm1(&g)).iter().zip(&host(&rt::expm1(&c))) {
        assert!(close(*a, *b), "expm1 {a} vs {b}");
    }
    for (a, b) in host(&rt::log1p(&g)).iter().zip(&host(&rt::log1p(&c))) {
        assert!(close(*a, *b), "log1p {a} vs {b}");
    }

    let z: Vec<Complex<f64>> =
        vec![Complex::new(1e-16, 0.0), Complex::new(0.0, 1e-16), Complex::new(1e-8, -1e-8), Complex::new(-1.0, 0.0)];
    let zg = rt::asarray((z.clone(), &dg));
    let zc = rt::asarray((z.clone(), &dc));
    let eg = host(&rt::expm1(&zg));
    let ec = host(&rt::expm1(&zc));
    assert_c64("complex expm1", &eg, &ec, 1e-12);
    let lg = host(&rt::log1p(&zg));
    let lc = host(&rt::log1p(&zc));
    assert_c64("complex log1p", &lg, &lc, 1e-12);
}

/// Complex arithmetic (the C++ operator surface), large-magnitude math, the
/// C99 hyperbolic/trig branches, and `pow` special values.
#[test]
fn regression_complex_arithmetic_and_edges() {
    require_device!();
    use num::Complex;
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let z1: Vec<Complex<f64>> = vec![Complex::new(1.0, 2.0), Complex::new(-3.0, 0.5), Complex::new(0.0, -1.5)];
    let z2: Vec<Complex<f64>> = vec![Complex::new(0.5, -1.0), Complex::new(2.0, 0.0), Complex::new(-1.0, 4.0)];
    let (ag, bg) = (rt::asarray((z1.clone(), &dg)), rt::asarray((z2.clone(), &dg)));
    let (ac, bc) = (rt::asarray((z1.clone(), &dc)), rt::asarray((z2.clone(), &dc)));
    assert_c64("c add", &host(&rt::add(&ag, &bg)), &host(&rt::add(&ac, &bc)), 1e-12);
    assert_c64("c sub", &host(&rt::sub(&ag, &bg)), &host(&rt::sub(&ac, &bc)), 1e-12);
    assert_c64("c mul", &host(&rt::mul(&ag, &bg)), &host(&rt::mul(&ac, &bc)), 1e-12);
    assert_c64("c div", &host(&rt::div(&ag, &bg)), &host(&rt::div(&ac, &bc)), 1e-12);
    assert_c64("c square", &host(&rt::square(&ag)), &host(&rt::square(&ac)), 1e-12);
    assert_c64("c ext_neg", &host(&rt::ext_neg(&ag)), &host(&rt::ext_neg(&ac)), 1e-12);

    // compound assigns
    let mut mg = rt::asarray((z1.clone(), &dg));
    let mut mc = rt::asarray((z1.clone(), &dc));
    rt::add_assign(&mut mg, &bg);
    rt::add_assign(&mut mc, &bc);
    assert_c64("c add_assign", &host(&mg), &host(&mc), 1e-12);
    let mut mg = rt::asarray((z1.clone(), &dg));
    let mut mc = rt::asarray((z1.clone(), &dc));
    rt::mul_assign(&mut mg, &bg);
    rt::mul_assign(&mut mc, &bc);
    assert_c64("c mul_assign", &host(&mg), &host(&mc), 1e-12);

    // large magnitudes: overflow-free abs/log/sqrt/sign
    let big: Vec<Complex<f64>> =
        vec![Complex::new(1e200, 1e200), Complex::new(-1e200, 1e200), Complex::new(3e150, -4e150)];
    let (gg, gc) = (rt::asarray((big.clone(), &dg)), rt::asarray((big.clone(), &dc)));
    assert_c64(
        "big abs",
        &host(&rt::abs(&gg)).iter().map(|x| Complex::new(*x, 0.0)).collect::<Vec<_>>(),
        &host(&rt::abs(&gc)).iter().map(|x| Complex::new(*x, 0.0)).collect::<Vec<_>>(),
        1e-12,
    );
    assert_c64("big log", &host(&rt::log(&gg)), &host(&rt::log(&gc)), 1e-12);
    assert_c64("big sqrt", &host(&rt::sqrt(&gg)), &host(&rt::sqrt(&gc)), 1e-12);
    assert_c64("big sign", &host(&rt::sign(&gg)), &host(&rt::sign(&gc)), 1e-12);

    // C99 hyperbolic/trig special values
    let ex: Vec<Complex<f64>> =
        vec![Complex::new(-800.0, 0.0), Complex::new(0.0, 800.0), Complex::new(800.0, 0.0), Complex::new(30.0, 1.0)];
    let (xg, xc) = (rt::asarray((ex.clone(), &dg)), rt::asarray((ex.clone(), &dc)));
    assert_c64("c sinh", &host(&rt::sinh(&xg)), &host(&rt::sinh(&xc)), 1e-12);
    assert_c64("c cosh", &host(&rt::cosh(&xg)), &host(&rt::cosh(&xc)), 1e-12);
    assert_c64("c tanh", &host(&rt::tanh(&xg)), &host(&rt::tanh(&xc)), 1e-12);
    assert_c64("c tan", &host(&rt::tan(&xg)), &host(&rt::tan(&xc)), 1e-12);

    // pow special values: 0^0 = 1, 0^1 = 0, 0^-1 = NaN (not 0/inf)
    let zero = Complex::new(0.0, 0.0);
    let z0 = rt::asarray((vec![zero], &dg));
    let z0c = rt::asarray((vec![zero], &dc));
    let y0 = rt::asarray((vec![zero], &dg));
    let y0c = rt::asarray((vec![zero], &dc));
    assert_c64("0^0", &host(&rt::pow(&z0, &y0)), &host(&rt::pow(&z0c, &y0c)), 1e-12);
    let y1 = rt::asarray((vec![Complex::new(1.0, 0.0)], &dg));
    let y1c = rt::asarray((vec![Complex::new(1.0, 0.0)], &dc));
    assert_c64("0^1", &host(&rt::pow(&z0, &y1)), &host(&rt::pow(&z0c, &y1c)), 1e-12);
    let ym1 = rt::asarray((vec![Complex::new(-1.0, 0.0)], &dg));
    let ym1c = rt::asarray((vec![Complex::new(-1.0, 0.0)], &dc));
    assert_c64("0^-1", &host(&rt::pow(&z0, &ym1)), &host(&rt::pow(&z0c, &ym1c)), 1e-12);
}

/// In-place `not` (owned path) compiles and matches the CPU.
#[test]
fn regression_inplace_not() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let bg = rt::asarray((vec![true, false, true, false], &dg));
    let bc = rt::asarray((vec![true, false, true, false], &dc));
    assert_eq!(host(&rt::not(bg)), host(&rt::not(bc)), "bool not in place");
    let ig = rt::asarray((vec![5i32, -1, 0, 7], &dg));
    let ic = rt::asarray((vec![5i32, -1, 0, 7], &dc));
    assert_eq!(host(&rt::not(ig)), host(&rt::not(ic)), "int not in place");
}

/// A negative integer exponent (scalar or tensor element) is rejected on
/// both devices.
#[test]
fn regression_integer_pow_negative_exponent() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let g = rt::asarray((vec![2i64, 3], &dg));
    let c = rt::asarray((vec![2i64, 3], &dc));
    assert!(rt::pow_f(&g, -1i64).is_err(), "this backend must reject a negative scalar exponent");
    assert!(rt::pow_f(&c, -1i64).is_err(), "cpu rejects a negative scalar exponent");

    // tensor exponent: negative elements are rejected too
    let eg = rt::asarray((vec![1i64, -2], &dg));
    let ec = rt::asarray((vec![1i64, -2], &dc));
    assert!(rt::pow_f(&g, &eg).is_err(), "this backend must reject a negative tensor exponent");
    assert!(rt::pow_f(&c, &ec).is_err(), "cpu rejects a negative tensor exponent");

    // scalar base, tensor exponent (the base may be negative)
    let idxg = rt::arange((0i64, 4, 1, &dg));
    let idxc = rt::arange((0i64, 4, 1, &dc));
    assert_eq!(host(&rt::pow(-2i64, &idxg)), host(&rt::pow(-2i64, &idxc)), "pow(scalar, tensor)");

    // the exponent is truncated to u32 as on the CPU
    let big = rt::asarray((vec![4294967296i64], &dg));
    let bigc = rt::asarray((vec![4294967296i64], &dc));
    let twog = rt::asarray((vec![2i64], &dg));
    let twoc = rt::asarray((vec![2i64], &dc));
    assert_eq!(host(&rt::pow(&twog, &big)), host(&rt::pow(&twoc, &bigc)), "pow exponent width");
}

/// Mixed pow dispatches on the promoted output, preserves exact integer
/// wrapping/truncation, and carries each scalar operand by its own type.
#[test]
fn regression_mixed_pow_promotion_methods() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let base = rt::asarray((vec![4i32, 9], &dg));
    let exp = rt::asarray((vec![0.5f32, 1.0], &dg));
    let out: Tensor<f64, _, _> = rt::pow(&base, &exp);
    assert_eq!(host(&out), vec![2.0f64, 9.0]);
    let scalar_exp: Tensor<f64, _, _> = rt::pow(&base, 0.5f32);
    let scalar_values = host(&scalar_exp);
    assert_eq!(scalar_values[0], 2.0);
    assert!((scalar_values[1] - 3.0).abs() < 1e-12);
    let scalar_base: Tensor<f64, _, _> = rt::pow(4i32, &exp);
    assert_eq!(host(&scalar_base), vec![2.0, 4.0]);

    let f32_base = rt::asarray((vec![4.0f32, 9.0], &dg));
    let f32_exp = rt::asarray((vec![0.5f32, 1.0], &dg));
    let f32_out: Tensor<f32, _, _> = rt::pow(&f32_base, &f32_exp);
    let f32_values = host(&f32_out);
    assert_eq!(f32_values[0], 2.0);
    assert_eq!(f32_values, vec![2.0, 9.0]);
    let wide: Tensor<f64, _, _> = rt::pow(&rt::asarray((vec![4.0f32], &dg)), 0.5f64);
    assert_eq!(host(&wide), vec![2.0]);
    let two64 = rt::asarray((vec![2i64], &dg));
    let inf: Tensor<f64, _, _> = rt::pow(&two64, 4294967296u64);
    assert_eq!(host(&inf), vec![f64::INFINITY]);

    let base_i8 = rt::asarray((vec![100i8], &dg));
    let base_u8 = rt::asarray((vec![200u8], &dg));
    assert_eq!(host(&rt::pow(&base_i8, 2i8)), vec![16i8]);
    assert_eq!(host(&rt::pow(&base_u8, 2u8)), vec![64u8]);
    assert_eq!(host(&rt::pow(&base_u8, 2i16)), vec![-25536i16]);
    assert_eq!(host(&rt::pow(&two64, 4294967296i64)), vec![1i64]);
    assert_eq!(host(&rt::pow(&two64, 4294967296u64)), vec![f64::INFINITY]);
    let u64_base = rt::asarray((vec![2u64], &dg));
    let reciprocal: Tensor<f64, _, _> = rt::pow(&u64_base, -1i64);
    assert_eq!(host(&reciprocal), vec![0.5]);
    let small = rt::asarray((vec![2i8, 3i8], &dg));
    assert_eq!(host(&rt::pow(&small, 10i16)), vec![1024i16, -6487]);

    let bool_exp = rt::asarray((vec![false, true], &dg));
    let bool_base = rt::asarray((vec![true, false], &dg));
    assert_eq!(host(&rt::pow(&base, &bool_exp)), vec![1i32, 9]);
    assert_eq!(host(&rt::pow(&bool_base, 2i32)), vec![1i32, 0]);
    assert_eq!(host(&rt::pow(&bool_base, 0.5f64)), vec![1.0, 0.0]);
}

/// Both complex widths keep their promoted width and accept negative
/// exponents, including every scalar-by-value ABI form.
#[test]
fn regression_mixed_complex_pow_widths() {
    require_device!();
    let dg = DeviceCuda::new(0);
    use num::Complex;
    let c32 = rt::asarray((vec![Complex::new(1.0f32, 1.0), Complex::new(2.0, -1.0)], &dg));
    let neg32 = rt::asarray((vec![Complex::new(-1.0f32, 0.0), Complex::new(2.0, 0.0)], &dg));
    let out32: Tensor<Complex<f32>, _, _> = rt::pow(&c32, &neg32);
    let got32 = host(&out32);
    assert!((got32[0] - Complex::new(0.5, -0.5)).norm() < 1e-6);
    assert!((got32[1] - Complex::new(3.0, -4.0)).norm() < 1e-6);
    let wide: Tensor<Complex<f64>, _, _> = rt::pow(&c32, 2.0f64);
    let got_wide = host(&wide);
    assert!((got_wide[0] - Complex::new(0.0, 2.0)).norm() < 1e-12);
    assert!((got_wide[1] - Complex::new(3.0, -4.0)).norm() < 1e-12);
    let scalar32: Tensor<Complex<f32>, _, _> = rt::pow(&c32, Complex::new(-1.0f32, 0.0));
    let got = host(&scalar32);
    assert!((got[0] - Complex::new(0.5f32, -0.5)).norm() < 1e-6);
    assert!((got[1] - Complex::new(0.4f32, 0.2)).norm() < 1e-6);
    let scalar32: Tensor<Complex<f64>, _, _> = rt::pow(&c32, -1i32);
    let got = host(&scalar32);
    assert!((got[0] - Complex::new(0.5, -0.5)).norm() < 1e-12);
    assert!((got[1] - Complex::new(0.4, 0.2)).norm() < 1e-12);
    let unit_exp = rt::asarray((vec![Complex::new(1.0f32, 0.0), Complex::new(2.0, 0.0)], &dg));
    let scalar_base32: Tensor<Complex<f32>, _, _> = rt::pow(Complex::new(1.0f32, 1.0), &unit_exp);
    let got = host(&scalar_base32);
    assert!((got[0] - Complex::new(1.0f32, 1.0)).norm() < 1e-5);
    assert!((got[1] - Complex::new(0.0f32, 2.0)).norm() < 1e-5);

    let c64 = rt::asarray((vec![Complex::new(1.0f64, 1.0), Complex::new(2.0, -1.0)], &dg));
    let neg = rt::asarray((vec![-1i32, 2], &dg));
    let out64: Tensor<Complex<f64>, _, _> = rt::pow(&c64, &neg);
    let got64 = host(&out64);
    assert!((got64[0] - Complex::new(0.5, -0.5)).norm() < 1e-12);
    assert!((got64[1] - Complex::new(3.0, -4.0)).norm() < 1e-12);
    let scalar64: Tensor<Complex<f64>, _, _> = rt::pow(&c64, Complex::new(-1.0f64, 0.0));
    let got = host(&scalar64);
    assert!((got[0] - Complex::new(0.5, -0.5)).norm() < 1e-12);
    assert!((got[1] - Complex::new(0.4, 0.2)).norm() < 1e-12);
    let scalar64: Tensor<Complex<f64>, _, _> = rt::pow(&c64, -1i32);
    let got = host(&scalar64);
    assert!((got[0] - Complex::new(0.5, -0.5)).norm() < 1e-12);
    assert!((got[1] - Complex::new(0.4, 0.2)).norm() < 1e-12);
    let unit_exp = rt::asarray((vec![Complex::new(1.0f64, 0.0), Complex::new(2.0, 0.0)], &dg));
    let scalar_base64: Tensor<Complex<f64>, _, _> = rt::pow(Complex::new(1.0f64, 1.0), &unit_exp);
    let got = host(&scalar_base64);
    assert!((got[0] - Complex::new(1.0, 1.0)).norm() < 1e-12);
    assert!((got[1] - Complex::new(0.0, 2.0)).norm() < 1e-12);
}

/// Real bases with complex exponents: scalar and tensor exponent forms in
/// both complex widths, against the CPU promotion result.
#[test]
fn regression_mixed_real_base_complex_exponent() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    use num::Complex;

    let close64 = |name: &str, got: &[Complex<f64>], want: &[Complex<f64>]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).norm() <= 1e-12 * w.norm().max(1.0), "{name}: {g:?} vs {w:?}");
        }
    };
    let close32 = |name: &str, got: &[Complex<f32>], want: &[Complex<f32>]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).norm() <= 1e-5 * w.norm().max(1.0), "{name}: {g:?} vs {w:?}");
        }
    };

    // i32 tensor base x c32 tensor exponent -> c64
    let base_i = rt::asarray((vec![4i32, 9], &dg));
    let base_ic = rt::asarray((vec![4i32, 9], &dc));
    let exp_c32 = rt::asarray((vec![Complex::new(0.5f32, 0.0), Complex::new(1.0, 0.0)], &dg));
    let exp_c32c = rt::asarray((vec![Complex::new(0.5f32, 0.0), Complex::new(1.0, 0.0)], &dc));
    let out: Tensor<Complex<f64>, _, _> = rt::pow(&base_i, &exp_c32);
    let want: Tensor<Complex<f64>, _, _> = rt::pow(&base_ic, &exp_c32c);
    close64("i32 x c32 tensor exponent", &host(&out), &host(&want));
    assert!((host(&out)[0] - Complex::new(2.0, 0.0)).norm() < 1e-12);

    // i32 tensor base x c64 scalar exponent -> c64
    let out: Tensor<Complex<f64>, _, _> = rt::pow(&base_i, Complex::new(0.5f64, 0.0));
    let want: Tensor<Complex<f64>, _, _> = rt::pow(&base_ic, Complex::new(0.5f64, 0.0));
    close64("i32 x c64 scalar exponent", &host(&out), &host(&want));

    // f32 tensor base x c32 scalar exponent -> c32
    let base_f32 = rt::asarray((vec![4.0f32, 9.0], &dg));
    let base_f32c = rt::asarray((vec![4.0f32, 9.0], &dc));
    let out: Tensor<Complex<f32>, _, _> = rt::pow(&base_f32, Complex::new(0.5f32, 0.0));
    let want: Tensor<Complex<f32>, _, _> = rt::pow(&base_f32c, Complex::new(0.5f32, 0.0));
    close32("f32 x c32 scalar exponent", &host(&out), &host(&want));

    // Real scalar base x complex tensor exponent (both complex widths).
    let out: Tensor<Complex<f64>, _, _> = rt::pow(4i32, &exp_c32);
    let want: Tensor<Complex<f64>, _, _> = rt::pow(4i32, &exp_c32c);
    close64("i32 scalar x c32 tensor exponent", &host(&out), &host(&want));
    let exp_c64 = rt::asarray((vec![Complex::new(0.5f64, 0.0), Complex::new(1.0, 0.0), Complex::new(0.25, 0.5)], &dg));
    let exp_c64c = rt::asarray((vec![Complex::new(0.5f64, 0.0), Complex::new(1.0, 0.0), Complex::new(0.25, 0.5)], &dc));
    let out: Tensor<Complex<f64>, _, _> = rt::pow(2.0f64, &exp_c64);
    let want: Tensor<Complex<f64>, _, _> = rt::pow(2.0f64, &exp_c64c);
    close64("f64 scalar x c64 tensor exponent", &host(&out), &host(&want));

    // f64 tensor base x c64 tensor exponent -> c64
    let base_f64 = rt::asarray((vec![4.0f64, 9.0, 16.0], &dg));
    let base_f64c = rt::asarray((vec![4.0f64, 9.0, 16.0], &dc));
    let out: Tensor<Complex<f64>, _, _> = rt::pow(&base_f64, &exp_c64);
    let want: Tensor<Complex<f64>, _, _> = rt::pow(&base_f64c, &exp_c64c);
    close64("f64 x c64 tensor exponent", &host(&out), &host(&want));
}

/// Signed tensor-exponent scans cover all broadcast layouts and both base
/// roles; an empty output returns before any scalar/exponent validation.
#[test]
fn regression_mixed_pow_exponent_scans() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let one = rt::asarray((vec![1i64, 2, 3, 4], &dg));
    let neg = rt::asarray((vec![-1i64, 2, -3, 4], &dg));
    assert!(rt::pow_f(2i64, &neg).is_err());
    assert!(rt::pow_f(&one, &neg).is_err());
    assert!(rt::pow_f(2i64, &neg.flip(0)).is_err());
    assert!(rt::pow_f(&one, &neg.flip(0)).is_err());
    assert!(rt::pow_f(2i64, &neg.broadcast_to(vec![2, 4])).is_err());
    assert!(rt::pow_f(&one, &neg.broadcast_to(vec![2, 4])).is_err());
    assert!(rt::pow_f(2i64, &neg.i((slice!(1, None),))).is_err());
    assert!(rt::pow_f(&one, &neg.i((slice!(1, None),))).is_err());
    let rank4 = neg.into_shape([1, 1, 1, 1, 4]);
    let rank5 = rank4.broadcast_to(vec![2, 1, 2, 1, 4]);
    assert!(rt::pow_f(2i64, &rank5).is_err());
    assert!(rt::pow_f(&one, &rank5).is_err());

    // Late negative detection: the only negative element is the trailing one
    // of a permuted rank-five layout, and the broadcast negative is only
    // reached in the last quarter of the scan.
    let mut late_vals = vec![1i64; 32];
    late_vals[31] = -2;
    let late_g = rt::asarray((late_vals.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let late_c = rt::asarray((late_vals, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let base_g = rt::asarray((vec![2i64; 32], &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let base_c = rt::asarray((vec![2i64; 32], &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    assert!(rt::pow_f(&base_g, &late_g).is_err(), "permuted generic late negative exponent");
    assert!(rt::pow_f(&base_c, &late_c).is_err(), "CPU permuted generic late negative exponent");
    assert!(rt::pow_f(2i64, &late_g).is_err(), "scalar base late negative exponent");
    assert!(rt::pow_f(2i64, &late_c).is_err(), "CPU scalar base late negative exponent");
    let late_bcast_src = rt::asarray((vec![1i64, 1, 1, -2], &dg)).into_shape([4, 1, 1, 1, 1]);
    let late_bcast = late_bcast_src.broadcast_to(vec![4, 2, 2, 2, 2]);
    let base_bcast = rt::asarray((vec![2i64; 64], &dg)).into_shape([4, 2, 2, 2, 2]);
    assert!(rt::pow_f(&base_bcast, &late_bcast).is_err(), "broadcast generic late negative exponent");
    assert!(rt::pow_f(2i64, &late_bcast).is_err(), "scalar base broadcast late negative exponent");

    let empty: Tensor<i64, _, _> = rt::zeros(([0, 2], &dg));
    let empty_neg = rt::asarray((vec![-1i64, -2], &dg));
    let empty_out: Tensor<i64, _, _> = rt::pow(&empty, -1i64);
    assert!(host(&empty_out.into_shape([0])).is_empty());
    let empty_out: Tensor<i64, _, _> = rt::pow(&empty, &empty_neg);
    assert!(host(&empty_out.into_shape([0])).is_empty());
    let empty_out: Tensor<i64, _, _> = rt::pow(2i64, &empty);
    assert!(host(&empty_out.into_shape([0])).is_empty());

    // Unsigned, float and bool exponents never require the integer scan.
    assert_eq!(host(&rt::pow(2u8, &rt::asarray((vec![3u32], &dg)))), vec![8u32]);
    assert_eq!(host(&rt::pow(2i32, &rt::asarray((vec![-1.0f64], &dg)))), vec![0.5]);
    assert_eq!(host(&rt::pow(2i32, &rt::asarray((vec![false, true], &dg)))), vec![1i32, 2]);
}

/// Valid pow launches at generic (permuted rank five) layouts: tensor/tensor,
/// scalar/tensor, and tensor/scalar across promoting widths; the values would
/// lose digits under a wrong-width compute. Error and zero-size cases stay in
/// the exponent-scan and integer-pow tests.
#[test]
fn regression_generic_pow_promotion_launches() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // signed base, unsigned tensor exponent: exact integer results
    let ibase: Vec<i64> = (0..32).map(|i| (i % 7) as i64 - 2).collect();
    let iexp: Vec<u8> = (0..32).map(|i| ((i % 3) as u8) + 1).collect();
    let bg = rt::asarray((ibase.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let eg = rt::asarray((iexp.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let bc = rt::asarray((ibase, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let ec = rt::asarray((iexp, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    assert_eq!(host_flat!(rt::pow(&bg, &eg)), host_flat!(rt::pow(&bc, &ec)), "generic pow tensor/tensor");
    assert_eq!(host_flat!(rt::pow(-2i64, &eg)), host_flat!(rt::pow(-2i64, &ec)), "generic pow scalar/tensor");

    // positive signed tensor exponent at permuted and broadcast generic layouts
    let sbase: Vec<i64> = (0..32).map(|i| (i % 4) as i64 + 1).collect();
    let sexp: Vec<i64> = (0..32).map(|i| (i % 3) as i64 + 1).collect();
    let sbg = rt::asarray((sbase.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let seg = rt::asarray((sexp.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let sbc = rt::asarray((sbase, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let sec = rt::asarray((sexp, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    assert_eq!(host_flat!(rt::pow(&sbg, &seg)), host_flat!(rt::pow(&sbc, &sec)), "generic pow signed tensor exponent");
    assert_eq!(
        host_flat!(rt::pow(2i64, &seg)),
        host_flat!(rt::pow(2i64, &sec)),
        "generic pow scalar base, signed exponent"
    );
    let bexp_src_g = rt::asarray((vec![1i64, 2, 3, 4], &dg)).into_shape([1, 2, 1, 2, 1]);
    let bexp_g = bexp_src_g.broadcast_to(vec![2, 2, 2, 2, 2]);
    let bexp_src_c = rt::asarray((vec![1i64, 2, 3, 4], &dc)).into_shape([1, 2, 1, 2, 1]);
    let bexp_c = bexp_src_c.broadcast_to(vec![2, 2, 2, 2, 2]);
    assert_eq!(
        host_flat!(rt::pow(&sbg, &bexp_g)),
        host_flat!(rt::pow(&sbc, &bexp_c)),
        "generic pow broadcast signed tensor exponent"
    );
    assert_eq!(
        host_flat!(rt::pow(2i64, &bexp_g)),
        host_flat!(rt::pow(2i64, &bexp_c)),
        "generic pow scalar base, broadcast signed exponent"
    );

    // float tensor base with an f64 scalar exponent: the compute width is
    // the promoted f64
    let fbase: Vec<f32> = (0..32).map(|i| ((i % 8) as f32) + 1.0).collect();
    let fg = rt::asarray((fbase.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let fc = rt::asarray((fbase, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let got: Vec<f64> = host_flat!(rt::pow(&fg, 0.5f64));
    let want: Vec<f64> = host_flat!(rt::pow(&fc, 0.5f64));
    assert_eq!(got.len(), 32);
    for (x, y) in got.iter().zip(&want) {
        assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "generic pow tensor/scalar {x} vs {y}");
    }

    // scalar base by value with an f64 tensor exponent
    let fexp: Vec<f64> = (0..32).map(|i| ((i % 4) as f64) * 0.25 + 0.5).collect();
    let fe_g = rt::asarray((fexp.clone(), &dg)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let fe_c = rt::asarray((fexp, &dc)).into_shape([2, 2, 2, 2, 2]).into_permute_dims((4, 3, 2, 1, 0));
    let got: Vec<f64> = host_flat!(rt::pow(9i32, &fe_g));
    let want: Vec<f64> = host_flat!(rt::pow(9i32, &fe_c));
    for (x, y) in got.iter().zip(&want) {
        assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "generic pow scalar/tensor float {x} vs {y}");
    }
}

/// Column-major devices: the tiled transpose and elementwise paths agree
/// with the CPU.
#[test]
fn regression_col_major_transpose() {
    require_device!();
    let mut dg = DeviceCuda::new(0);
    dg.set_default_order(ColMajor);
    let mut dc = DeviceCpuSerial::default();
    dc.set_default_order(ColMajor);
    for (m, n) in [(64usize, 64usize), (128, 100), (100, 128)] {
        let base = rt::arange((0.0f64, (m * n) as f64, 1.0, &dg)).into_shape([m, n]);
        let basec = rt::arange((0.0f64, (m * n) as f64, 1.0, &dc)).into_shape([m, n]);
        let bv = base.view();
        let bvc = basec.view();
        let bt = bv.swapaxes(0, 1);
        let btc = bvc.swapaxes(0, 1);
        let got = bt.to_contig(ColMajor).into_owned();
        let want = btc.to_contig(ColMajor).into_owned();
        assert_eq!(host_nd(&got), host_nd(&want), "col-major T-read {m}x{n}");

        let mut dst: Tensor<f64, _, _> = rt::zeros(([n, m], &dg));
        let dstv = dst.view_mut();
        let mut dtv = dstv.into_permute_dims((1, 0));
        dtv.assign(&base);
        let mut dstc: Tensor<f64, _, _> = rt::zeros(([n, m], &dc));
        let dstcv = dstc.view_mut();
        let mut dtvc = dstcv.into_permute_dims((1, 0));
        dtvc.assign(&basec);
        assert_eq!(host_nd(&dst), host_nd(&dstc), "col-major T-write {m}x{n}");
    }
}

/// Integer `round`/`signbit` compile and match the CPU (integer round is
/// the identity, unsigned signbit is always false).
#[test]
fn regression_integer_round_signbit() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let vals = vec![-3i64, -1, 0, 2, 5];
    let g = rt::asarray((vals.clone(), &dg));
    let c = rt::asarray((vals.clone(), &dc));
    assert_eq!(host(&rt::round(&g)), host(&rt::round(&c)), "round i64");
    assert_eq!(host(&rt::signbit(&g)), host(&rt::signbit(&c)), "signbit i64");

    let u = rt::asarray((vec![0u32, 1, u32::MAX], &dg));
    let uc = rt::asarray((vec![0u32, 1, u32::MAX], &dc));
    assert_eq!(host(&rt::signbit(&u)), host(&rt::signbit(&uc)), "signbit u32");

    let i8g = rt::asarray((vec![-2i8, 0, 3], &dg));
    let i8c = rt::asarray((vec![-2i8, 0, 3], &dc));
    assert_eq!(host(&rt::round(&i8g)), host(&rt::round(&i8c)), "round i8");
    assert_eq!(host(&rt::signbit(&i8g)), host(&rt::signbit(&i8c)), "signbit i8");

    // float signbit keeps the sign of -0.0
    let fg = rt::asarray((vec![-0.0f32, 0.0], &dg));
    let fc = rt::asarray((vec![-0.0f32, 0.0], &dc));
    assert_eq!(host(&rt::signbit(&fg)), host(&rt::signbit(&fc)), "signbit f32");
}

/// Integer division families agree on the zero-divisor contract (0; the CPU
/// device panics on Rust's `/` and `%`, a documented divergence).
#[test]
fn regression_int_div_zero_contract() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let g = rt::asarray((vec![7i32, -8, i32::MIN], &dg));
    let z = rt::asarray((vec![0i32, 0, -1], &dg));
    assert_eq!(host(&rt::div(&g, &z)), vec![0, 0, i32::MIN], "div by zero");
    assert_eq!(host(&rt::rem(&g, &z)), vec![0, 0, 0], "rem by zero");
    assert_eq!(host(&rt::floor_divide(&g, &z)), vec![0, 0, i32::MIN], "floor_divide by zero");
    let mut accg = rt::asarray((vec![7i32, -8], &dg));
    let z2 = rt::asarray((vec![0i32, 0], &dg));
    rt::div_assign(&mut accg, &z2);
    assert_eq!(host(&accg), vec![0, 0], "div assign by zero");
}

/// Every public signed-width division route guards zero and signed MIN/-1.
#[test]
fn regression_signed_div_sentinel_routes() {
    require_device!();
    let dg = DeviceCuda::new(0);

    macro_rules! check_signed_routes {
        ($t:ty) => {{
            let min = <$t>::MIN;
            let dividends = rt::asarray((vec![min, min, -7, 7, 9], &dg));
            let divisors = rt::asarray((vec![-1 as $t, 1, 3, -3, 0], &dg));
            let expected = vec![min, min, -2, -2, 0];
            assert_eq!(host(&rt::div(&dividends, &divisors)), expected, "{} borrowed", stringify!($t));
            assert_eq!(host(&(&dividends / &divisors)), expected, "{} operator", stringify!($t));
            assert_eq!(host(&rt::div(dividends.clone(), &divisors)), expected, "{} owned left", stringify!($t));
            assert_eq!(host(&rt::div(&dividends, divisors.clone())), expected, "{} owned right", stringify!($t));

            let minus_ones = rt::full(([5], -1 as $t, &dg));
            assert_eq!(
                host(&rt::div(&dividends, -1 as $t)),
                vec![min, min, 7, -7, -9],
                "{} scalar right",
                stringify!($t)
            );
            assert_eq!(
                host(&rt::div(dividends.clone(), -1 as $t)),
                vec![min, min, 7, -7, -9],
                "{} owned scalar",
                stringify!($t)
            );
            assert_eq!(host(&rt::div(&dividends, 0 as $t)), vec![0 as $t; 5], "{} scalar zero", stringify!($t));
            assert_eq!(
                host(&rt::div(dividends.clone(), 0 as $t)),
                vec![0 as $t; 5],
                "{} owned scalar zero",
                stringify!($t)
            );
            assert_eq!(host(&rt::div(min, &minus_ones)), vec![min; 5], "{} scalar left", stringify!($t));
            assert_eq!(host(&rt::div(0 as $t, &divisors)), vec![0 as $t; 5], "{} scalar left zero", stringify!($t));
            assert_eq!(host(&rt::div(-1 as $t, &dividends)), vec![0; 5], "{} reversed roles", stringify!($t));
            assert_eq!(
                host(&rt::div(&minus_ones, rt::full(([5], min, &dg)))),
                vec![0; 5],
                "{} owned reversed roles",
                stringify!($t)
            );

            let mut assigned = dividends.clone();
            rt::div_assign(&mut assigned, &divisors);
            assert_eq!(host(&assigned), expected, "{} assign", stringify!($t));
            assigned /= -1 as $t;
            assert_eq!(host(&assigned), vec![min, min, 2, 2, 0], "{} operator assign", stringify!($t));
            assigned /= 0 as $t;
            assert_eq!(host(&assigned), vec![0 as $t; 5], "{} operator assign zero", stringify!($t));

            let mut output = rt::full(([5], 0 as $t, &dg));
            rt::div_with_output(&dividends, &divisors, output.view_mut());
            assert_eq!(host(&output), expected, "{} with_output", stringify!($t));
        }};
    }

    check_signed_routes!(i8);
    check_signed_routes!(i16);
    check_signed_routes!(i32);
    check_signed_routes!(i64);
    check_signed_routes!(isize);
}

/// Unsigned division keeps zero->0 and exact MAX controls on every route.
#[test]
fn regression_unsigned_div_zero_and_max_routes() {
    require_device!();
    let dg = DeviceCuda::new(0);

    macro_rules! check_unsigned_routes {
        ($t:ty) => {{
            let max = <$t>::MAX;
            let dividends = rt::asarray((vec![0 as $t, 1, max, max - 1], &dg));
            let divisors = rt::asarray((vec![0 as $t, 1, 3, 0], &dg));
            let expected = vec![0 as $t, 1, max / 3, 0];
            assert_eq!(host(&rt::div(&dividends, &divisors)), expected, "{} borrowed", stringify!($t));
            assert_eq!(host(&rt::div(dividends.clone(), &divisors)), expected, "{} owned left", stringify!($t));
            assert_eq!(host(&rt::div(&dividends, divisors.clone())), expected, "{} owned right", stringify!($t));
            assert_eq!(
                host(&rt::div(&dividends, 3 as $t)),
                vec![0, 0, max / 3, (max - 1) / 3],
                "{} scalar right",
                stringify!($t)
            );
            assert_eq!(host(&rt::div(max, &divisors)), vec![0, max, max / 3, 0], "{} scalar left", stringify!($t));
            assert_eq!(host(&rt::div(&dividends, 0 as $t)), vec![0 as $t; 4], "{} scalar zero", stringify!($t));
            assert_eq!(host(&rt::div(0 as $t, &divisors)), vec![0 as $t; 4], "{} scalar left zero", stringify!($t));
            let mut assigned = dividends.clone();
            rt::div_assign(&mut assigned, &divisors);
            assert_eq!(host(&assigned), expected, "{} assign", stringify!($t));
            assigned /= 0 as $t;
            assert_eq!(host(&assigned), vec![0 as $t; 4], "{} operator assign zero", stringify!($t));
            let mut output = rt::full(([4], 0 as $t, &dg));
            rt::div_with_output(&dividends, &divisors, output.view_mut());
            assert_eq!(host(&output), expected, "{} with_output", stringify!($t));
            assert_eq!(host(&rt::ext_div(&dividends, &divisors)), expected, "{} ext_div", stringify!($t));
            assert_eq!(host(&rt::ext_div(&dividends, 0 as $t)), vec![0 as $t; 4], "{} ext scalar zero", stringify!($t));
            assert_eq!(
                host(&rt::ext_div(0 as $t, &divisors)),
                vec![0 as $t; 4],
                "{} ext scalar left zero",
                stringify!($t)
            );
        }};
    }

    check_unsigned_routes!(u8);
    check_unsigned_routes!(u16);
    check_unsigned_routes!(u32);
    check_unsigned_routes!(u64);
    check_unsigned_routes!(usize);
}

/// Public scalar operands convert to the tensor width before the launch.
#[test]
fn regression_public_div_scalar_converted_width() {
    require_device!();
    let dg = DeviceCuda::new(0);

    let min64 = rt::asarray((vec![i64::MIN; 3], &dg));
    assert_eq!(host(&rt::div(&min64, -1i8)), vec![i64::MIN; 3]);
    assert_eq!(host(&rt::div(min64.clone(), -1i8)), vec![i64::MIN; 3]);
    assert_eq!(host(&rt::div(-1i64, &min64)), vec![0i64; 3]);
    assert_eq!(host(&rt::div(-1i8, &min64)), vec![0i64; 3]);

    let minus_one64 = rt::asarray((vec![-1i64], &dg));
    assert_eq!(host(&rt::div(i32::MIN, &minus_one64)), vec![2_147_483_648i64]);
    assert_eq!(host(&rt::div(i8::MIN, &minus_one64)), vec![128i64]);
    assert_eq!(host(&rt::div(&minus_one64, i32::MIN)), vec![0i64]);
    assert_eq!(host(&rt::div(&minus_one64, i8::MIN)), vec![0i64]);

    let min32 = rt::asarray((vec![i32::MIN], &dg));
    assert_eq!(host(&rt::div(&min32, -1i8)), vec![i32::MIN]);
    assert_eq!(host(&rt::div(i32::MIN, &min32)), vec![1i32]);
    assert_eq!(host(&rt::div(&min64, 0i8)), vec![0i64; 3]);
    assert_eq!(host(&rt::div(0i8, &min64)), vec![0i64; 3]);
}

/// `ext_div` guards its pre-cast integer operands and preserves IEEE mixed output.
#[test]
fn regression_ext_div_integer_and_ieee_sentinels() {
    require_device!();
    let dg = DeviceCuda::new(0);

    macro_rules! check_signed_ext_div {
        ($t:ty) => {{
            let min = <$t>::MIN;
            let dividends = rt::asarray((vec![min, min, -7, 7, 9], &dg));
            let divisors = rt::asarray((vec![-1 as $t, 1, 3, -3, 0], &dg));
            let expected = vec![min, min, -2, -2, 0];
            assert_eq!(host(&rt::ext_div(&dividends, &divisors)), expected, "{} tensor", stringify!($t));
            assert_eq!(
                host(&rt::ext_div(&dividends, -1 as $t)),
                vec![min, min, 7, -7, -9],
                "{} scalar right",
                stringify!($t)
            );
            assert_eq!(host(&rt::ext_div(&dividends, 0 as $t)), vec![0 as $t; 5], "{} scalar zero", stringify!($t));
            assert_eq!(host(&rt::ext_div(0 as $t, &divisors)), vec![0 as $t; 5], "{} scalar left zero", stringify!($t));
            assert_eq!(host(&rt::ext_div(7 as $t, &divisors)), vec![-7, 7, 2, -2, 0], "{} scalar left", stringify!($t));
        }};
    }

    check_signed_ext_div!(i8);
    check_signed_ext_div!(i16);
    check_signed_ext_div!(i32);
    check_signed_ext_div!(i64);
    check_signed_ext_div!(isize);

    let min32 = rt::asarray((vec![i32::MIN], &dg));
    let min64 = rt::asarray((vec![i64::MIN], &dg));
    let minus_one64 = rt::asarray((vec![-1i64], &dg));
    let out: Tensor<i64, _, _> = rt::ext_div(&min32, &minus_one64);
    assert_eq!(host(&out), vec![2_147_483_648i64], "ext_div pre-cast i32/i64");
    let out: Tensor<i64, _, _> = rt::ext_div(i32::MIN, &minus_one64);
    assert_eq!(host(&out), vec![2_147_483_648i64], "ext_div pre-cast scalar i32/i64");
    let out: Tensor<i64, _, _> = rt::ext_div(&min64, -1i32);
    assert_eq!(host(&out), vec![i64::MIN], "ext_div pre-cast i64/i32");

    let signed = rt::asarray((vec![0i64, -1, 1, 0], &dg));
    let unsigned = rt::asarray((vec![2u64, 0, 2, 0], &dg));
    let out: Tensor<f64, _, _> = rt::ext_div(&signed, &unsigned);
    assert_f64_bits(&host(&out), &[0.0, f64::NEG_INFINITY, 0.5, f64::NAN], "ext_div i64/u64 tensor");
    let out: Tensor<f64, _, _> = rt::ext_div(&unsigned, &signed);
    assert_f64_bits(&host(&out), &[f64::INFINITY, -0.0, 2.0, f64::NAN], "ext_div u64/i64 tensor");
    let out: Tensor<f64, _, _> = rt::ext_div(&signed, 0u64);
    assert_f64_bits(&host(&out), &[f64::NAN, f64::NEG_INFINITY, f64::INFINITY, f64::NAN], "ext_div scalar right");
    let out: Tensor<f64, _, _> = rt::ext_div(0u64, &signed);
    assert_f64_bits(&host(&out), &[f64::NAN, -0.0, 0.0, f64::NAN], "ext_div scalar left");
}

/// The existing remainder builder guards every public integer route; `%` between tensors stays
/// matmul.
#[test]
fn regression_integer_rem_route_audit() {
    require_device!();
    let dg = DeviceCuda::new(0);

    macro_rules! check_signed_rem_routes {
        ($t:ty) => {{
            let min = <$t>::MIN;
            let dividends = rt::asarray((vec![min, -7, 7, 9], &dg));
            let divisors = rt::asarray((vec![-1 as $t, 3, -3, 0], &dg));
            let expected = vec![0 as $t, -1, 1, 0];
            assert_eq!(host(&rt::rem(&dividends, &divisors)), expected, "{} borrowed", stringify!($t));
            assert_eq!(host(&rt::rem(dividends.clone(), &divisors)), expected, "{} owned left", stringify!($t));
            assert_eq!(host(&rt::rem(&dividends, divisors.clone())), expected, "{} owned right", stringify!($t));
            assert_eq!(host(&rt::rem(&dividends, -1 as $t)), vec![0 as $t; 4], "{} scalar right", stringify!($t));
            assert_eq!(host(&rt::rem(&dividends, 0 as $t)), vec![0 as $t; 4], "{} scalar zero", stringify!($t));
            assert_eq!(host(&rt::rem(min, &divisors)), vec![0, -2, -2, 0], "{} scalar left", stringify!($t));
            assert_eq!(host(&rt::rem(0 as $t, &divisors)), vec![0 as $t; 4], "{} scalar left zero", stringify!($t));
            assert_eq!(host(&(min % divisors.clone())), vec![0, -2, -2, 0], "{} scalar operator", stringify!($t));

            let mut assigned = dividends.clone();
            rt::rem_assign(&mut assigned, &divisors);
            assert_eq!(host(&assigned), expected, "{} assign", stringify!($t));
            assigned %= -1 as $t;
            assert_eq!(host(&assigned), vec![0 as $t; 4], "{} operator assign", stringify!($t));
            assigned %= 0 as $t;
            assert_eq!(host(&assigned), vec![0 as $t; 4], "{} operator assign zero", stringify!($t));

            let mut output = rt::full(([4], 0 as $t, &dg));
            rt::rem_with_output(&dividends, &divisors, output.view_mut());
            assert_eq!(host(&output), expected, "{} with_output", stringify!($t));
        }};
    }

    check_signed_rem_routes!(i8);
    check_signed_rem_routes!(i16);
    check_signed_rem_routes!(i32);
    check_signed_rem_routes!(i64);
    check_signed_rem_routes!(isize);

    let left = rt::asarray((vec![1i32, 2, 3, 4], &dg)).into_shape([2, 2]);
    let right = rt::asarray((vec![5i32, 6, 7, 8], &dg)).into_shape([2, 2]);
    assert_eq!(host_flat!(&left % &right), vec![19, 22, 43, 50], "tensor % tensor remains matmul");
    assert_eq!(host_flat!(5i32 % &right), vec![0, 5, 5, 5], "scalar % tensor remains remainder");
}

fn direct_div_values<TA, TB, TC>(device: &DeviceCuda, a: &[TA], b: &[TB]) -> Vec<TC>
where
    TA: crate::backend::dtype::CudaDType,
    TB: crate::backend::dtype::CudaDType,
    TC: crate::backend::dtype::CudaDType,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + OpDivAPI<TA, TB, TC, IxD>,
{
    let a = rt::asarray((a.to_vec(), device));
    let b = rt::asarray((b.to_vec(), device));
    let layout = a.layout().clone();
    let mut storage = <DeviceCuda as DeviceCreationAnyAPI<TC>>::uninit_impl(device, a.size()).rstsr_unwrap();
    OpDivAPI::<TA, TB, TC, IxD>::op_mutc_refa_refb(
        device,
        storage.raw_mut(),
        &layout,
        a.raw(),
        a.layout(),
        b.raw(),
        b.layout(),
    )
    .rstsr_unwrap();
    // SAFETY: the device op wrote every element of the fresh output layout.
    let storage = unsafe { <DeviceCuda as DeviceCreationAnyAPI<TC>>::assume_init_impl(storage) }.rstsr_unwrap();
    host(&Tensor::new(storage, layout))
}

fn direct_div_scalar_rhs_values<TA, TB, TC>(device: &DeviceCuda, a: &[TA], b: TB) -> Vec<TC>
where
    TA: crate::backend::dtype::CudaDType,
    TB: crate::backend::dtype::CudaDType,
    TC: crate::backend::dtype::CudaDType,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + OpDivAPI<TA, TB, TC, IxD>,
{
    let a = rt::asarray((a.to_vec(), device));
    let layout = a.layout().clone();
    let mut storage = <DeviceCuda as DeviceCreationAnyAPI<TC>>::uninit_impl(device, a.size()).rstsr_unwrap();
    OpDivAPI::<TA, TB, TC, IxD>::op_mutc_refa_numb(device, storage.raw_mut(), &layout, a.raw(), a.layout(), b)
        .rstsr_unwrap();
    // SAFETY: the device op wrote every element of the fresh output layout.
    let storage = unsafe { <DeviceCuda as DeviceCreationAnyAPI<TC>>::assume_init_impl(storage) }.rstsr_unwrap();
    host(&Tensor::new(storage, layout))
}

fn direct_div_scalar_lhs_values<TA, TB, TC>(device: &DeviceCuda, a: TA, b: &[TB]) -> Vec<TC>
where
    TA: crate::backend::dtype::CudaDType,
    TB: crate::backend::dtype::CudaDType,
    TC: crate::backend::dtype::CudaDType,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + OpDivAPI<TA, TB, TC, IxD>,
{
    let b = rt::asarray((b.to_vec(), device));
    let layout = b.layout().clone();
    let mut storage = <DeviceCuda as DeviceCreationAnyAPI<TC>>::uninit_impl(device, b.size()).rstsr_unwrap();
    OpDivAPI::<TA, TB, TC, IxD>::op_mutc_numa_refb(device, storage.raw_mut(), &layout, a, b.raw(), b.layout())
        .rstsr_unwrap();
    // SAFETY: the device op wrote every element of the fresh output layout.
    let storage = unsafe { <DeviceCuda as DeviceCreationAnyAPI<TC>>::assume_init_impl(storage) }.rstsr_unwrap();
    host(&Tensor::new(storage, layout))
}

/// Direct mixed traits use the operands' computation width, not the output width.
/// Signed narrowing casts are C++17 implementation-defined; unsigned destinations use modulo and
/// float destinations use floating conversion rules. These are measured CUDA and HIP outputs.
#[test]
fn regression_direct_mixed_div_classifier() {
    require_device!();
    let dg = DeviceCuda::new(0);

    assert_eq!(direct_div_values::<i32, i32, i64>(&dg, &[i32::MIN, 0, 7], &[-1, 0, 2]), vec![-2_147_483_648i64, 0, 3]);
    assert_eq!(direct_div_values::<i32, i32, f32>(&dg, &[i32::MIN, 0, 7], &[-1, 0, 2]), vec![
        -2_147_483_648.0f32,
        0.0,
        3.0
    ]);
    assert_eq!(direct_div_values::<i32, i32, u32>(&dg, &[i32::MIN, 0, 7], &[-1, 0, 2]), vec![2_147_483_648u32, 0, 3]);
    assert_eq!(direct_div_values::<i64, i64, i32>(&dg, &[i64::MIN, 0, 7], &[-1, 0, 2]), vec![0i32, 0, 3]);
    assert_eq!(direct_div_values::<i32, i64, i64>(&dg, &[i32::MIN, 0, 7], &[-1i64, 0, 2]), vec![
        2_147_483_648i64,
        0,
        3
    ]);
    assert_eq!(direct_div_values::<i64, i32, i64>(&dg, &[i64::MIN, 0, 7], &[-1i32, 0, 2]), vec![i64::MIN, 0, 3]);
    assert_eq!(direct_div_scalar_rhs_values::<i32, i64, i64>(&dg, &[i32::MIN, 7], -1i64), vec![2_147_483_648i64, -7]);
    assert_eq!(direct_div_scalar_rhs_values::<i64, i32, i64>(&dg, &[i64::MIN, 7], -1i32), vec![i64::MIN, -7]);
    assert_eq!(direct_div_scalar_lhs_values::<i32, i64, i64>(&dg, i32::MIN, &[-1i64, 2]), vec![
        2_147_483_648i64,
        -1_073_741_824
    ]);
    assert_eq!(direct_div_scalar_lhs_values::<i64, i32, i64>(&dg, i64::MIN, &[-1i32, 2]), vec![
        i64::MIN,
        -4_611_686_018_427_387_904
    ]);
    assert_eq!(direct_div_values::<i32, i64, i32>(&dg, &[i32::MIN, 0, 7], &[-1i64, 0, 2]), vec![i32::MIN, 0, 3]);
    assert_eq!(direct_div_values::<i64, i32, i32>(&dg, &[i64::MIN, 0, 7], &[-1i32, 0, 2]), vec![0i32, 0, 3]);
    assert_eq!(direct_div_values::<i8, i8, i8>(&dg, &[i8::MIN, 0, 7], &[-1, 0, 2]), vec![-128i8, 0, 3]);
    assert_eq!(direct_div_values::<i8, i8, i16>(&dg, &[i8::MIN, 0, 7], &[-1, 0, 2]), vec![128i16, 0, 3]);
    assert_eq!(direct_div_values::<i8, i8, f32>(&dg, &[i8::MIN, 0, 7], &[-1, 0, 2]), vec![128.0f32, 0.0, 3.0]);
    assert_eq!(direct_div_values::<i16, i16, i8>(&dg, &[i16::MIN, 0, 7], &[-1, 0, 2]), vec![0i8, 0, 3]);
    assert_eq!(direct_div_values::<i8, i16, i8>(&dg, &[i8::MIN, 0, 7], &[-1i16, 0, 2]), vec![-128i8, 0, 3]);
    assert_eq!(direct_div_values::<i64, i64, u64>(&dg, &[i64::MIN, 0, 7], &[-1, 0, 2]), vec![
        9_223_372_036_854_775_808u64,
        0,
        3
    ]);
    assert_eq!(direct_div_values::<i64, u64, i64>(&dg, &[i64::MIN, 0, 7], &[u64::MAX, 0, 2]), vec![0i64, 0, 3]);
    assert_eq!(direct_div_values::<u64, i64, u64>(&dg, &[u64::MAX, 0, 7], &[i64::MIN, 0, 2]), vec![1u64, 0, 3]);
    assert_eq!(direct_div_values::<f32, f64, f64>(&dg, &[1.5f32, -7.5], &[0.5f64, 2.5]), vec![3.0f64, -3.0]);
    assert_eq!(
        direct_div_values::<f32, f32, i32>(&dg, &[7.0f32, 0.0, -7.0], &[2.0, 0.0, 2.0]),
        vec![3i32, 0, -3],
        "legacy float/float->int zero guard"
    );

    let source = rt::asarray((vec![i32::MIN, 7], &dg));
    let dest = rt::asarray((vec![-1i64, 2], &dg));
    let (source, la) = source.into_raw_parts();
    let (mut dest, lb) = dest.into_raw_parts();
    OpRConsumeDivAPI::<i32, i64, IxD>::op_muta_refb(&dg, dest.raw_mut(), &lb, source.raw(), &la).rstsr_unwrap();
    assert_eq!(host(&Tensor::new(dest, lb)), vec![2_147_483_648i64, 3]);

    let source = rt::asarray((vec![i64::MIN, 7], &dg));
    let dest = rt::asarray((vec![-1i32, 2], &dg));
    let (source, la) = source.into_raw_parts();
    let (mut dest, lb) = dest.into_raw_parts();
    OpRConsumeDivAPI::<i64, i32, IxD>::op_muta_refb(&dg, dest.raw_mut(), &lb, source.raw(), &la).rstsr_unwrap();
    assert_eq!(host(&Tensor::new(dest, lb)), vec![0i32, 3]);

    let dest = rt::asarray((vec![-1i64, 2], &dg));
    let (mut dest, lb) = dest.into_raw_parts();
    OpRConsumeDivAPI::<i32, i64, IxD>::op_muta_numb(&dg, dest.raw_mut(), &lb, i32::MIN).rstsr_unwrap();
    assert_eq!(host(&Tensor::new(dest, lb)), vec![2_147_483_648i64, -1_073_741_824]);

    let dest = rt::asarray((vec![-1i32, 2], &dg));
    let (mut dest, lb) = dest.into_raw_parts();
    OpRConsumeDivAPI::<i64, i32, IxD>::op_muta_numb(&dg, dest.raw_mut(), &lb, i64::MIN).rstsr_unwrap();
    assert_eq!(host(&Tensor::new(dest, lb)), vec![0i32, 0]);

    let dest = rt::asarray((vec![i32::MIN, 7], &dg));
    let source = rt::asarray((vec![-1i64, 2], &dg));
    let (mut dest, lb) = dest.into_raw_parts();
    let (source, la) = source.into_raw_parts();
    OpDivAssignAPI::<i32, i64, IxD>::op_muta_refb(&dg, dest.raw_mut(), &lb, source.raw(), &la).rstsr_unwrap();
    assert_eq!(host(&Tensor::new(dest, lb)), vec![i32::MIN, 3]);

    let dest = rt::asarray((vec![i64::MIN, 7], &dg));
    let source = rt::asarray((vec![-1i32, 2], &dg));
    let (mut dest, lb) = dest.into_raw_parts();
    let (source, la) = source.into_raw_parts();
    OpDivAssignAPI::<i64, i32, IxD>::op_muta_refb(&dg, dest.raw_mut(), &lb, source.raw(), &la).rstsr_unwrap();
    assert_eq!(host(&Tensor::new(dest, lb)), vec![i64::MIN, 3]);
}

/// Sequential type/role changes and a genuine Generic layout must not reuse the wrong expression.
#[test]
fn regression_div_generic_layout_and_cache() {
    require_device!();
    let mut dg = DeviceCuda::new(0);
    dg.set_default_order(RowMajor);

    let min32 = rt::asarray((vec![i32::MIN; 3], &dg));
    let minus_one32 = rt::asarray((vec![-1i32; 3], &dg));
    let min64 = rt::asarray((vec![i64::MIN; 3], &dg));
    let minus_one64 = rt::asarray((vec![-1i64; 3], &dg));
    assert_eq!(host(&rt::div(&min32, &minus_one32)), vec![i32::MIN; 3]);
    assert_eq!(host(&rt::div(i64::MIN, &minus_one64)), vec![i64::MIN; 3]);
    assert_eq!(host(&rt::div(&min32, minus_one32.clone())), vec![i32::MIN; 3]);
    assert_eq!(host(&rt::ext_div(&min64, &minus_one64)), vec![i64::MIN; 3]);

    let dividends = (0..72)
        .map(|i| match i % 8 {
            0 => i32::MIN,
            1 => -1,
            2 => 7,
            3 => 0,
            4 => 9,
            5 => -7,
            6 => 1,
            _ => -2,
        })
        .collect::<Vec<_>>();
    let divisors = (0..72)
        .map(|i| match i % 6 {
            0 => -1i32,
            1 => 1,
            2 => 0,
            3 => 3,
            4 => -3,
            _ => 2,
        })
        .collect::<Vec<_>>();
    let expected = (0..72)
        .map(|i| match (dividends[i], divisors[i]) {
            (i32::MIN, -1) => i32::MIN,
            (_, 0) => 0,
            (x, y) => x / y,
        })
        .collect::<Vec<_>>();
    let scalar_expected = dividends.iter().map(|&x| if x == i32::MIN { x } else { -x }).collect::<Vec<_>>();
    let shape = [2, 3, 2, 3, 2];
    let permute = (4, 3, 2, 1, 0);
    let a = rt::asarray((dividends, &dg)).into_shape(shape).into_permute_dims(permute);
    let b = rt::asarray((divisors, &dg)).into_shape(shape).into_permute_dims(permute);
    let want = rt::asarray((expected, &dg)).into_shape(shape).into_permute_dims(permute);
    assert_eq!(host_flat!(rt::div(&a, &b)), host_flat!(want), "Generic tensor/tensor");

    let scalar_want = rt::asarray((scalar_expected, &dg)).into_shape(shape).into_permute_dims(permute);
    assert_eq!(host_flat!(rt::div(&a, -1i32)), host_flat!(scalar_want), "Generic scalar right");
    assert_eq!(host(&rt::div(&min64, &minus_one64)), vec![i64::MIN; 3]);
    let mut assigned = min32.clone();
    rt::div_assign(&mut assigned, &minus_one32);
    assert_eq!(host(&assigned), vec![i32::MIN; 3]);
}

/// Float IEEE division and finite complex division keep their existing expressions.
#[test]
fn regression_float_complex_div_unchanged() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let values = rt::asarray((vec![1.0f32, -1.0, 0.0], &dg));
    let zeros = rt::asarray((vec![0.0f32; 3], &dg));
    let out = host(&rt::div(&values, &zeros));
    assert_eq!(out[0], f32::INFINITY);
    assert_eq!(out[1], f32::NEG_INFINITY);
    assert!(out[2].is_nan());

    let left = rt::asarray((vec![num::Complex::new(1.0f64, 2.0), num::Complex::new(-3.0, 0.5)], &dg));
    let right = rt::asarray((vec![num::Complex::new(2.0f64, -1.0), num::Complex::new(1.0, 1.0)], &dg));
    let left_c = rt::asarray((vec![num::Complex::new(1.0f64, 2.0), num::Complex::new(-3.0, 0.5)], &dc));
    let right_c = rt::asarray((vec![num::Complex::new(2.0f64, -1.0), num::Complex::new(1.0, 1.0)], &dc));
    assert_eq!(host(&rt::div(&left, &right)), host(&rt::div(&left_c, &right_c)));
}

/// `maximum`/`minimum`/`clip` keep the NaN payload and the CPU/NumPy tie
/// break for signed zero; `rem` returns the canonical NaN.
#[test]
fn regression_nan_payload_and_zero_ties() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let nan32 = f32::from_bits(0x7fc12345);
    let ag = rt::asarray((vec![nan32], &dg));
    let ac = rt::asarray((vec![nan32], &dc));
    let oneg = rt::asarray((vec![1.0f32], &dg));
    let onec = rt::asarray((vec![1.0f32], &dc));
    assert_eq!(
        host(&rt::maximum(&ag, &oneg))[0].to_bits(),
        host(&rt::maximum(&ac, &onec))[0].to_bits(),
        "f32 maximum NaN payload"
    );
    assert_eq!(
        host(&rt::minimum(&oneg, &ag))[0].to_bits(),
        host(&rt::minimum(&onec, &ac))[0].to_bits(),
        "f32 minimum NaN payload"
    );
    let clip_g = rt::clip(&ag, (0.0f32, 1.0f32));
    let clip_c = rt::clip(&ac, (0.0f32, 1.0f32));
    assert_eq!(host(&clip_g)[0].to_bits(), host(&clip_c)[0].to_bits(), "f32 clip NaN payload");

    macro_rules! zero_ties {
        ($t:ty, $($x:expr, $y:expr);*) => {{
            $(
                let xg = rt::asarray((vec![$x as $t], &dg));
                let yg = rt::asarray((vec![$y as $t], &dg));
                let xc = rt::asarray((vec![$x as $t], &dc));
                let yc = rt::asarray((vec![$y as $t], &dc));
                let (mg, mc) = (host(&rt::maximum(&xg, &yg))[0], host(&rt::maximum(&xc, &yc))[0]);
                let (ng, nc) = (host(&rt::minimum(&xg, &yg))[0], host(&rt::minimum(&xc, &yc))[0]);
                assert_eq!(mg.to_bits(), mc.to_bits(), "maximum zero tie ({}, {})", $x, $y);
                assert_eq!(ng.to_bits(), nc.to_bits(), "minimum zero tie ({}, {})", $x, $y);
            )*
        }};
    }
    zero_ties!(f32, 0.0, -0.0; -0.0, 0.0);
    zero_ties!(f64, 0.0, -0.0; -0.0, 0.0);

    let inf = rt::asarray((vec![f64::INFINITY], &dg));
    let two = rt::asarray((vec![2.0f64], &dg));
    assert_eq!(host(&rt::rem(&inf, &two))[0].to_bits(), f64::NAN.to_bits(), "rem(inf, 2) NaN pattern");
}

/// Bool bitwise ops and their compound assigns match the CPU.
#[test]
fn regression_bool_bitwise() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let av = vec![true, true, false, false];
    let bv = vec![true, false, true, false];
    let ag = rt::asarray((av.clone(), &dg));
    let bg = rt::asarray((bv.clone(), &dg));
    let ac = rt::asarray((av, &dc));
    let bc = rt::asarray((bv, &dc));
    assert_eq!(host(&rt::bitand(&ag, &bg)), host(&rt::bitand(&ac, &bc)), "bool bitand");
    assert_eq!(host(&rt::bitor(&ag, &bg)), host(&rt::bitor(&ac, &bc)), "bool bitor");
    assert_eq!(host(&rt::bitxor(&ag, &bg)), host(&rt::bitxor(&ac, &bc)), "bool bitxor");
    let mut mg = rt::asarray((vec![true, false], &dg));
    let mut mc = rt::asarray((vec![true, false], &dc));
    let rhs_g = rt::asarray((vec![false, true], &dg));
    let rhs_c = rt::asarray((vec![false, true], &dc));
    rt::bitxor_assign(&mut mg, &rhs_g);
    rt::bitxor_assign(&mut mc, &rhs_c);
    assert_eq!(host(&mg), host(&mc), "bool bitxor assign");
}

/// Complex -> bool assign (nonzero test) and complex `==`/`!=`.
#[test]
fn regression_complex_bool_cast_and_equality() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let vals = vec![num::Complex::new(0.0f64, 0.0), num::Complex::new(1.0, 0.0), num::Complex::new(0.0, -2.0)];
    let cg = rt::asarray((vals.clone(), &dg));
    let cc = rt::asarray((vals, &dc));
    let mut bg: Tensor<bool, _, _> = rt::full(([3], false, &dg));
    let mut bc: Tensor<bool, _, _> = rt::full(([3], false, &dc));
    bg.assign(&cg);
    bc.assign(&cc);
    assert_eq!(host(&bg), host(&bc), "complex -> bool cast");

    let other = vec![num::Complex::new(0.0f64, 0.0), num::Complex::new(1.0, 0.0), num::Complex::new(3.0, 0.0)];
    let og = rt::asarray((other.clone(), &dg));
    let oc = rt::asarray((other, &dc));
    assert_eq!(host(&rt::equal(&cg, &og)), host(&rt::equal(&cc, &oc)), "complex equal");
    assert_eq!(host(&rt::not_equal(&cg, &og)), host(&rt::not_equal(&cc, &oc)), "complex not_equal");
}

/// `ext_add`/`ext_sub`/`ext_mul`/`ext_div` follow the CPU promotion table
/// for integer/float and real/complex pairs.
#[test]
fn regression_mixed_ext_arithmetic() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let ig = rt::asarray((vec![1i32, 2, 3], &dg));
    let ic = rt::asarray((vec![1i32, 2, 3], &dc));
    let fg = rt::asarray((vec![0.5f64, 1.5, 2.5], &dg));
    let fc = rt::asarray((vec![0.5f64, 1.5, 2.5], &dc));
    assert_eq!(host(&rt::ext_add(&ig, &fg)), host(&rt::ext_add(&ic, &fc)), "ext_add i32+f64");
    assert_eq!(host(&rt::ext_sub(&ig, &fg)), host(&rt::ext_sub(&ic, &fc)), "ext_sub i32-f64");
    assert_eq!(host(&rt::ext_mul(&fg, &ig)), host(&rt::ext_mul(&fc, &ic)), "ext_mul f64*i32");
    assert_eq!(host(&rt::ext_div(&fg, &ig)), host(&rt::ext_div(&fc, &ic)), "ext_div f64/i32");

    // f32 with i8 promotes to f32
    let f32g = rt::asarray((vec![0.5f32, 1.5], &dg));
    let f32c = rt::asarray((vec![0.5f32, 1.5], &dc));
    let i8g = rt::asarray((vec![2i8, 4], &dg));
    let i8c = rt::asarray((vec![2i8, 4], &dc));
    assert_eq!(host(&rt::ext_mul(&f32g, &i8g)), host(&rt::ext_mul(&f32c, &i8c)), "ext_mul f32*i8");

    // real with complex promotes to complex
    let cg = rt::asarray((vec![num::Complex::new(1.0f64, 2.0), num::Complex::new(3.0, 4.0)], &dg));
    let cc = rt::asarray((vec![num::Complex::new(1.0f64, 2.0), num::Complex::new(3.0, 4.0)], &dc));
    let rg = rt::asarray((vec![1.0f64, 2.0], &dg));
    let rc = rt::asarray((vec![1.0f64, 2.0], &dc));
    assert_eq!(host(&rt::ext_add(&cg, &rg)), host(&rt::ext_add(&cc, &rc)), "ext_add c64+f64");
    assert_eq!(host(&rt::ext_div(&cg, &rg)), host(&rt::ext_div(&cc, &rc)), "ext_div c64/f64");
}

/// Kernel fills cover complex and half dtypes (no host round-trip), and
/// half comparisons compile.
#[test]
fn regression_fill_complex_half_and_half_compare() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let cg: Tensor<num::Complex<f64>, _, _> = rt::full(([3], num::Complex::new(1.5, -2.0), &dg));
    let cc: Tensor<num::Complex<f64>, _, _> = rt::full(([3], num::Complex::new(1.5, -2.0), &dc));
    assert_eq!(host(&cg), host(&cc), "complex fill");

    let hg: Tensor<half::f16, _, _> = rt::full(([4], half::f16::from_f32(2.5), &dg));
    let hc: Tensor<half::f16, _, _> = rt::full(([4], half::f16::from_f32(2.5), &dc));
    assert_eq!(host(&hg), host(&hc), "f16 fill");
    let bg: Tensor<half::bf16, _, _> = rt::full(([4], half::bf16::from_f32(-1.5), &dg));
    let bc: Tensor<half::bf16, _, _> = rt::full(([4], half::bf16::from_f32(-1.5), &dc));
    assert_eq!(host(&bg), host(&bc), "bf16 fill");

    let a: Tensor<half::f16, _, _> = rt::full(([4], half::f16::from_f32(1.0), &dg));
    let b: Tensor<half::f16, _, _> = rt::full(([4], half::f16::from_f32(2.0), &dg));
    let ac: Tensor<half::f16, _, _> = rt::full(([4], half::f16::from_f32(1.0), &dc));
    let bc2: Tensor<half::f16, _, _> = rt::full(([4], half::f16::from_f32(2.0), &dc));
    assert_eq!(host(&rt::greater(&a, &b)), host(&rt::greater(&ac, &bc2)), "f16 comparison");
}

/// `arange` length and elements match the CPU (and NumPy) across the float
/// widths and large integer ranges.
#[test]
fn regression_arange_parity() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let cases: Vec<(f64, f64, f64)> = vec![(0.5, 0.51, 0.01), (0.0, 1.0, 0.1), (1.0, 0.0, -0.1), (0.0, 0.3, 0.1)];
    for (s, e, st) in cases {
        let g = rt::arange((s, e, st, &dg));
        let c = rt::arange((s, e, st, &dc));
        assert_eq!(g.size(), c.size(), "arange f64 len ({s}, {e}, {st})");
        assert_eq!(host(&g), host(&c), "arange f64 values ({s}, {e}, {st})");
    }
    for (s, e, st) in [(0.0f32, 1.0f32, 0.01f32), (0.5f32, 0.51f32, 0.01f32), (0.0f32, 1.0f32, 0.1f32)] {
        let g = rt::arange((s, e, st, &dg));
        let c = rt::arange((s, e, st, &dc));
        assert_eq!(g.size(), c.size(), "arange f32 len ({s}, {e}, {st})");
        assert_eq!(host(&g), host(&c), "arange f32 values ({s}, {e}, {st})");
    }
    // NumPy lengths for the float cases above (pinned reference)
    assert_eq!(rt::arange((0.5f64, 0.51, 0.01, &dc)).size(), 2);
    assert_eq!(rt::arange((0.0f32, 1.0, 0.01f32, &dg)).size(), 100);

    // large i64 ranges survive without the f64 round-trip
    let big = rt::arange((i64::MAX - 5, i64::MAX, 1i64, &dg));
    let bigc = rt::arange((i64::MAX - 5, i64::MAX, 1i64, &dc));
    assert_eq!(host(&big), host(&bigc), "arange i64 near MAX");
    let hi = rt::arange((1i64 << 60, (1i64 << 60) + 10, 1i64, &dg));
    let hic = rt::arange((1i64 << 60, (1i64 << 60) + 10, 1i64, &dc));
    assert_eq!(host(&hi), host(&hic), "arange i64 above 2^53");

    // narrow integer dtypes span more than 127 elements without index truncation
    let i8g = rt::arange((-128i8, 127i8, 1i8, &dg));
    let i8c = rt::arange((-128i8, 127i8, 1i8, &dc));
    assert_eq!(host(&i8g), host(&i8c), "arange i8 wide range");

    // half widths follow NumPy `HALF_fill` (f32 evaluation, delta from the
    // second element)
    let h = half::f16::from_f32;
    for (s, e, st) in [(h(0.0), h(1.0), h(0.1)), (h(0.5), h(10.5), h(0.1)), (h(0.0), h(65504.0), h(1000.0))] {
        let g = rt::arange((s, e, st, &dg));
        let c = rt::arange((s, e, st, &dc));
        assert_eq!(g.size(), c.size(), "arange f16 len ({s}, {e}, {st})");
        assert_eq!(host(&g), host(&c), "arange f16 values ({s}, {e}, {st})");
    }
    // np.arange(np.float16(0.5), np.float16(10.5), np.float16(0.1), dtype=np.float16)
    let f16g = host(&rt::arange((h(0.5), h(10.5), h(0.1), &dg)));
    let pinned: [half::f16; 5] = [0x3800u16, 0x38cd, 0x399a, 0x490e, 0x491b].map(half::f16::from_bits);
    assert_eq!(&f16g[..3], &pinned[..3], "arange f16 head (NumPy pinned)");
    assert_eq!(&f16g[96..98], &pinned[3..], "arange f16 tail (NumPy pinned)");

    // bf16 has no NumPy counterpart; it must still agree with the CPU
    let b = half::bf16::from_f32;
    let (s, e, st) = (b(0.5), b(10.5), b(0.1));
    let g = rt::arange((s, e, st, &dg));
    let c = rt::arange((s, e, st, &dc));
    assert_eq!(host(&g), host(&c), "arange bf16");
}

/// Empty-tensor host reads take the zero-length safe path.
#[test]
fn regression_zero_length_host_read() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let e: Tensor<f64, _, _> = rt::zeros(([0], &dg));
    assert!(host(&e).is_empty(), "zero-length D2H");
}

/// `linspace` matches the CPU within a few ulps and exactly at the endpoints.
/// The CPU may contract the multiply-add under `-fp-contract=fast`, so bitwise
/// equality across devices is not a guarantee.
#[test]
fn regression_linspace_close() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();
    let assert_close_f64 = |g: &[f64], c: &[f64], s: f64, e: f64, n: usize| {
        assert_eq!(g.len(), c.len(), "linspace f64 length ({s}, {e}, {n})");
        for (i, (x, y)) in g.iter().zip(c).enumerate() {
            let tol = 4.0 * f64::EPSILON * x.abs().max(y.abs()).max(1.0);
            assert!(
                x.to_bits() == y.to_bits() || (x - y).abs() <= tol,
                "linspace f64 ({s}, {e}, {n}) element {i}: device {x:?} vs cpu {y:?} (|d| = {:e}, tol = {tol:e})",
                (x - y).abs()
            );
        }
        assert_eq!(g[0].to_bits(), s.to_bits(), "linspace f64 start ({s}, {e}, {n})");
        assert_eq!(g[n - 1].to_bits(), e.to_bits(), "linspace f64 endpoint ({s}, {e}, {n})");
    };
    for (s, e, n) in [(0.0f64, 1.0, 17usize), (0.1, 0.9, 10), (-2.5, 3.7, 33)] {
        let g = host(&rt::linspace((s, e, n, &dg)));
        let c = host(&rt::linspace((s, e, n, &dc)));
        assert_close_f64(&g, &c, s, e, n);
    }
    let assert_close_f32 = |g: &[f32], c: &[f32], s: f32, e: f32, n: usize| {
        assert_eq!(g.len(), c.len(), "linspace f32 length ({s}, {e}, {n})");
        for (i, (x, y)) in g.iter().zip(c).enumerate() {
            let tol = 4.0 * f32::EPSILON * x.abs().max(y.abs()).max(1.0);
            assert!(
                x.to_bits() == y.to_bits() || (x - y).abs() <= tol,
                "linspace f32 ({s}, {e}, {n}) element {i}: device {x:?} vs cpu {y:?} (|d| = {:e}, tol = {tol:e})",
                (x - y).abs()
            );
        }
        assert_eq!(g[0].to_bits(), s.to_bits(), "linspace f32 start ({s}, {e}, {n})");
        assert_eq!(g[n - 1].to_bits(), e.to_bits(), "linspace f32 endpoint ({s}, {e}, {n})");
    };
    for (s, e, n) in [(0.0f32, 1.0, 17usize), (0.1, 0.9, 10), (-2.5, 3.7, 33)] {
        let g = host(&rt::linspace((s, e, n, &dg)));
        let c = host(&rt::linspace((s, e, n, &dc)));
        assert_close_f32(&g, &c, s, e, n);
    }
}

/// Arithmetic negation (`-a`, `rt::neg`, `.neg()`): free/operator/method,
/// owned-in-place and strided forms; signed integers, floats, complex and
/// half (unsigned/bool stay excluded by the CPU-compatible `Neg` bound).
/// The signed minimum is a defined value (wrap), not C unary-minus UB.
#[test]
fn core_neg_api_forms() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // i32: operator, free function, method (borrowed -> fresh output)
    let ig = rt::asarray((vec![1i32, -4, 0, 7], &dg));
    let ic = rt::asarray((vec![1i32, -4, 0, 7], &dc));
    assert_eq!(host(&-&ig), host(&-&ic), "neg operator");
    assert_eq!(host(&rt::neg(&ig)), host(&rt::neg(&ic)), "rt::neg");
    assert_eq!(host(&TensorNegAPI::neg(&ig)), host(&TensorNegAPI::neg(&ic)), "neg method");

    // owned destination reuses the buffer in place (op_muta)
    let og = rt::asarray((vec![5i32, -6], &dg));
    let neg_owned = -og;
    assert_eq!(host(&neg_owned), vec![-5, 6], "neg owned in place");

    // strided view (stepped + flipped)
    let base_g = rt::arange((0i32, 12, 1, &dg)).into_shape([3, 4]);
    let base_c = rt::arange((0i32, 12, 1, &dc)).into_shape([3, 4]);
    let st_g = base_g.i((.., slice!(None, None, 2)));
    let st_c = base_c.i((.., slice!(None, None, 2)));
    assert_eq!(crate::host_nd(&-&st_g), crate::host_nd(&-&st_c), "neg strided");

    // float, complex, half
    let fg = rt::asarray((vec![1.5f64, -0.0, f64::NAN], &dg));
    let fc = rt::asarray((vec![1.5f64, -0.0, f64::NAN], &dc));
    let ng = host(&rt::neg(&fg));
    for (x, y) in ng.iter().zip(host(&rt::neg(&fc))) {
        assert!((x.is_nan() && y.is_nan()) || *x == y, "neg f64 {x} vs {y}");
    }
    assert_eq!(ng[1].to_bits(), 0.0f64.to_bits(), "neg preserves the sign flip of -0.0");
    use num::Complex;
    let zg = rt::asarray((vec![Complex::new(1.0f64, 2.0), Complex::new(-3.0, -4.0)], &dg));
    let zc = rt::asarray((vec![Complex::new(1.0f64, 2.0), Complex::new(-3.0, -4.0)], &dc));
    assert_eq!(host(&rt::neg(&zg)), host(&rt::neg(&zc)), "neg c64");
    let h = half::f16::from_f32;
    let hg = rt::asarray((vec![h(1.5), h(-2.5)], &dg));
    let hc = rt::asarray((vec![h(1.5), h(-2.5)], &dc));
    assert_eq!(host(&rt::neg(&hg)), host(&rt::neg(&hc)), "neg f16");

    // signed minimum is defined (wraps, NumPy-style); the CPU device would
    // panic on `-MIN` in a debug build, so this cell is pinned
    let ming = rt::asarray((vec![i32::MIN, 1, -3], &dg));
    assert_eq!(host(&rt::neg(&ming)), vec![i32::MIN, -1, 3], "neg i32::MIN");
    let mini8g = rt::asarray((vec![i8::MIN, 0, -1], &dg));
    assert_eq!(host(&rt::neg(&mini8g)), vec![i8::MIN, 0, 1], "neg i8::MIN");
    // the shared expression also defines ext_neg at the minimum
    assert_eq!(host(&rt::ext_neg(&mini8g)), vec![i8::MIN, 0, 1], "ext_neg i8::MIN");
}

/// `ext_bitand`/`ext_bitor`/`ext_bitxor` follow the CPU promotion table
/// (bool pairs, bool/integer, mixed integer widths), with tensor-tensor,
/// tensor-scalar and scalar-tensor forms.
#[test]
fn core_ext_bitwise_promoted() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // bool & bool -> bool
    let bg = rt::asarray((vec![true, false, true], &dg));
    let bc = rt::asarray((vec![true, false, true], &dc));
    let b2g = rt::asarray((vec![true, true, false], &dg));
    let b2c = rt::asarray((vec![true, true, false], &dc));
    assert_eq!(host(&rt::ext_bitand(&bg, &b2g)), host(&rt::ext_bitand(&bc, &b2c)), "bool&bool");
    assert_eq!(host(&rt::ext_bitor(&bg, &b2g)), host(&rt::ext_bitor(&bc, &b2c)), "bool|bool");
    assert_eq!(host(&rt::ext_bitxor(&bg, &b2g)), host(&rt::ext_bitxor(&bc, &b2c)), "bool^bool");

    // bool with integer promotes to the integer
    let ig = rt::asarray((vec![6i32, -1, 0], &dg));
    let ic = rt::asarray((vec![6i32, -1, 0], &dc));
    let rg: Tensor<i32, _, _> = rt::ext_bitand(&bg, &ig);
    let rc: Tensor<i32, _, _> = rt::ext_bitand(&bc, &ic);
    assert_eq!(host(&rg), host(&rc), "bool&i32 -> i32");

    // mixed widths promote (i8 ^ u8 -> i16)
    let a8g = rt::asarray((vec![0x0Fi8, -2], &dg));
    let a8c = rt::asarray((vec![0x0Fi8, -2], &dc));
    let b8g = rt::asarray((vec![0xF0u8, 3], &dg));
    let b8c = rt::asarray((vec![0xF0u8, 3], &dc));
    let xg: Tensor<i16, _, _> = rt::ext_bitxor(&a8g, &b8g);
    let xc: Tensor<i16, _, _> = rt::ext_bitxor(&a8c, &b8c);
    assert_eq!(host(&xg), host(&xc), "i8^u8 -> i16");
    let og: Tensor<i16, _, _> = rt::ext_bitor(&a8g, &b8g);
    let oc: Tensor<i16, _, _> = rt::ext_bitor(&a8c, &b8c);
    assert_eq!(host(&og), host(&oc), "i8|u8 -> i16");

    // tensor-scalar and scalar-tensor forms
    assert_eq!(host(&rt::ext_bitand(&ig, 3i32)), host(&rt::ext_bitand(&ic, 3i32)), "tensor&scalar");
    assert_eq!(host(&rt::ext_bitor(5i32, &ig)), host(&rt::ext_bitor(5i32, &ic)), "scalar|tensor");
    assert_eq!(
        host(&rt::ext_bitxor(&ig, 0xFu8)),
        host(&rt::ext_bitxor(&ic, 0xFu8)),
        "mixed-width scalar (i32 ^ u8 -> i32)"
    );

    // strided operand
    let base_g = rt::arange((0i64, 12, 1, &dg)).into_shape([3, 4]);
    let base_c = rt::arange((0i64, 12, 1, &dc)).into_shape([3, 4]);
    let st_g = base_g.i((.., slice!(None, None, 2)));
    let st_c = base_c.i((.., slice!(None, None, 2)));
    assert_eq!(
        crate::host_nd(&rt::ext_bitand(&st_g, &st_g)),
        crate::host_nd(&rt::ext_bitand(&st_c, &st_c)),
        "strided ext_bitand"
    );
}

/// `ext_shl`/`ext_shr` mirror the CPU array-API shift rules, not the
/// masked ordinary shifts: a left count that is negative, unrepresentable
/// or reaches the promoted width yields 0; a right count saturates at
/// width-1 (signed values sign-fill). Mixed-width and bool operands
/// promote like the CPU.
#[test]
fn core_ext_shift_cpu_rules() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let valg = rt::asarray((vec![3i32, -9, 12345], &dg));
    let valc = rt::asarray((vec![3i32, -9, 12345], &dc));

    // ordinary in-range counts: CPU parity through every call form
    let cnt = rt::asarray((vec![0i32, 1, 4], &dg));
    let cntc = rt::asarray((vec![0i32, 1, 4], &dc));
    assert_eq!(host(&rt::ext_shl(&valg, &cnt)), host(&rt::ext_shl(&valc, &cntc)), "ext_shl basic");
    assert_eq!(host(&rt::ext_shr(&valg, &cnt)), host(&rt::ext_shr(&valc, &cntc)), "ext_shr basic");
    assert_eq!(host(&rt::ext_shl(&valg, 2i32)), host(&rt::ext_shl(&valc, 2i32)), "ext_shl tensor-scalar");
    assert_eq!(host(&rt::ext_shl(1i32, &cnt)), host(&rt::ext_shl(1i32, &cntc)), "ext_shl scalar-tensor");
    assert_eq!(host(&rt::ext_shr(&valg, 2i32)), host(&rt::ext_shr(&valc, 2i32)), "ext_shr tensor-scalar");
    assert_eq!(host(&rt::ext_shr(12345i32, &cnt)), host(&rt::ext_shr(12345i32, &cntc)), "ext_shr scalar-tensor");

    // negative, exact-width, and huge-positive counts (promoted width 64):
    // shl -> 0, shr -> clamp at 63
    let badg = rt::asarray((vec![-1i64, 64, i64::MAX], &dg));
    let badc = rt::asarray((vec![-1i64, 64, i64::MAX], &dc));
    let slg = host(&rt::ext_shl(&valg, &badg));
    let slc = host(&rt::ext_shl(&valc, &badc));
    assert_eq!(slg, slc, "ext_shl out-of-range counts vs cpu");
    assert_eq!(slg, vec![0, 0, 0], "ext_shl out-of-range pinned");
    let srg = host(&rt::ext_shr(&valg, &badg));
    let src = host(&rt::ext_shr(&valc, &badc));
    assert_eq!(srg, src, "ext_shr out-of-range counts vs cpu");
    // counts clamp to width-1: 3 >> 63 = 0, -9 >> 63 = -1 (sign fill)
    assert_eq!(srg, vec![0, -1, 0], "ext_shr clamp pinned");

    // negative dividend, signed right shift saturates to all-ones
    let one = rt::asarray((vec![-2i32], &dg));
    let onec = rt::asarray((vec![-2i32], &dc));
    let huge = rt::asarray((vec![u32::MAX], &dg));
    let hugc = rt::asarray((vec![u32::MAX], &dc));
    assert_eq!(host(&rt::ext_shr(&one, &huge)), host(&rt::ext_shr(&onec, &hugc)), "ext_shr -2 huge count");
    assert_eq!(host(&rt::ext_shr(&one, &huge)), vec![-1], "ext_shr -2 saturate pinned");

    // mixed-width promotion (i8 << u16 -> i32) and bool-to-int
    let a8g = rt::asarray((vec![1i8, 3, -2], &dg));
    let a8c = rt::asarray((vec![1i8, 3, -2], &dc));
    let w16g = rt::asarray((vec![1u16, 2, 40], &dg));
    let w16c = rt::asarray((vec![1u16, 2, 40], &dc));
    let pg: Tensor<i32, _, _> = rt::ext_shl(&a8g, &w16g);
    let pc: Tensor<i32, _, _> = rt::ext_shl(&a8c, &w16c);
    assert_eq!(host(&pg), host(&pc), "i8<<u16 -> i32 (40 >= 32 gives 0)");
    let bg = rt::asarray((vec![true, false, true], &dg));
    let bc = rt::asarray((vec![true, false, true], &dc));
    let cnt8g = rt::asarray((vec![1i8, 0, 3], &dg));
    let cnt8c = rt::asarray((vec![1i8, 0, 3], &dc));
    let bshg: Tensor<i8, _, _> = rt::ext_shl(&bg, &cnt8g);
    let bshc: Tensor<i8, _, _> = rt::ext_shl(&bc, &cnt8c);
    assert_eq!(host(&bshg), host(&bshc), "bool<<i8 -> i8");
}

/// Consuming remainder: owned-left (`rt::rem(a, &b)` -> LConsume),
/// owned-right (`rt::rem(&a, b)` -> RConsume) and scalar-left operator
/// routes (`5 % owned`), with zero divisors and `MIN % -1` defined as 0.
#[test]
fn core_consume_rem_forms() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // owned-left and owned-right routes (noncommutative: check both orders)
    let ag = rt::asarray((vec![-7i32, 7, -3, 9], &dg));
    let ac = rt::asarray((vec![-7i32, 7, -3, 9], &dc));
    let bg = rt::asarray((vec![3i32, 4, 3, 5], &dg));
    let bc = rt::asarray((vec![3i32, 4, 3, 5], &dc));
    let lg = host(&rt::rem(ag, &bg));
    let lc = host(&rt::rem(ac, &bc));
    assert_eq!(lg, lc, "rem owned-left vs cpu");
    assert_eq!(lg, vec![-1, 3, 0, 4], "rem owned-left pinned (Rust truncated %)");
    let rg = host(&rt::rem(&bg, rt::asarray((vec![2i32, 3, 5, 7], &dg))));
    let rc = host(&rt::rem(&bc, rt::asarray((vec![2i32, 3, 5, 7], &dc))));
    assert_eq!(rg, rc, "rem owned-right vs cpu");
    assert_eq!(rg, vec![1, 1, 3, 5], "rem owned-right pinned");

    // float owned-route remainder takes the divisor's sign (NumPy); the
    // CPU owned route keeps Rust `%` — see the lib.rs divergence list
    let fg = rt::asarray((vec![-5.5f64, 5.5, -3.0], &dg));
    let f2g = rt::asarray((vec![2.0f64, -2.0, 2.0], &dg));
    let fgot = host(&rt::rem(fg, &f2g));
    assert_eq!(fgot, vec![0.5, -0.5, 1.0], "rem owned-left float (NumPy sign-of-divisor)");

    // scalar-left operator route on an owned tensor (`OpRConsumeRemAPI`)
    let og = rt::asarray((vec![7i32, -7, 5], &dg));
    let oc = rt::asarray((vec![7i32, -7, 5], &dc));
    assert_eq!(host(&(5i32 % og.clone())), host(&(5i32 % oc)), "scalar % owned vs cpu");
    assert_eq!(host(&(5i32 % og)), vec![5, 5, 0], "scalar % owned pinned");
    // owned % scalar reuses the owned buffer (LConsume route)
    let og2 = rt::asarray((vec![7i32, -7, 0], &dg));
    assert_eq!(host(&rt::rem(og2, 3i32)), vec![1, -1, 0], "owned % scalar");

    // zero divisor and MIN % -1 are defined as 0 (NumPy); the CPU device
    // panics on both in debug and release, so these cells are pinned. The
    // owned-left cells take LConsume, the owned-right cells RConsume.
    let zg = rt::asarray((vec![5i32, -5], &dg));
    let z0 = rt::asarray((vec![0i32, 0], &dg));
    assert_eq!(host(&rt::rem(zg, &z0)), vec![0, 0], "rem by zero");
    let ming = rt::asarray((vec![i32::MIN, 5], &dg));
    let mone = rt::asarray((vec![-1i32, -1], &dg));
    assert_eq!(host(&rt::rem(ming, &mone)), vec![0, 0], "rem MIN % -1");
    let mini8 = rt::asarray((vec![i8::MIN], &dg));
    let onei8 = rt::asarray((vec![-1i8], &dg));
    assert_eq!(host(&rt::rem(mini8, &onei8)), vec![0], "rem i8 MIN % -1");
    let minus_one_owned = rt::asarray((vec![-1i32], &dg));
    assert_eq!(host(&(i32::MIN % minus_one_owned)), vec![0], "scalar MIN % owned -1");

    // true owned-right route (`rt::rem(&a, owned_b)` -> RConsume)
    let zg_r = rt::asarray((vec![5i32, -5], &dg));
    let z0_r = rt::asarray((vec![0i32, 0], &dg));
    assert_eq!(host(&rt::rem(&zg_r, z0_r)), vec![0, 0], "rem owned-right by zero");
    let ming_r = rt::asarray((vec![i32::MIN, 5], &dg));
    let mone_r = rt::asarray((vec![-1i32, -1], &dg));
    assert_eq!(host(&rt::rem(&ming_r, mone_r)), vec![0, 0], "rem owned-right MIN % -1");
    let mini8_r = rt::asarray((vec![i8::MIN], &dg));
    let onei8_r = rt::asarray((vec![-1i8], &dg));
    assert_eq!(host(&rt::rem(&mini8_r, onei8_r)), vec![0], "rem owned-right i8 MIN % -1");

    // scalar-left route zero cases (`x % owned_b` -> OpRConsumeRemAPI::op_muta_numb)
    let z0_scalar = rt::asarray((vec![0i32, 0], &dg));
    assert_eq!(host(&(5i32 % z0_scalar)), vec![0, 0], "scalar % owned zero divisor");
    let vals_scalar = rt::asarray((vec![7i32, -7], &dg));
    assert_eq!(host(&(0i32 % vals_scalar)), vec![0, 0], "scalar zero % owned");
    // float zero divisor stays NaN (NumPy)
    let fz = rt::asarray((vec![1.5f64], &dg));
    let fz0 = rt::asarray((vec![0.0f64], &dg));
    let got = host(&rt::rem(fz, &fz0));
    assert!(got[0].is_nan(), "rem float by zero is NaN, got {got:?}");
}

/// Right-consuming shifts (`&a << owned_b`, `1 << a`): the owned right
/// operand is both destination and count provider; the ordinary CUDA
/// masked-count semantics are preserved (negative counts wrap into
/// range, full-width counts mask to zero).
#[test]
fn core_rconsume_shift_masked() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // in-range counts: CPU parity for tensor and scalar-left forms
    let valg = rt::asarray((vec![1i32, 3, -5], &dg));
    let valc = rt::asarray((vec![1i32, 3, -5], &dc));
    let cntg = rt::asarray((vec![0i32, 2, 3], &dg));
    let cntc = rt::asarray((vec![0i32, 2, 3], &dc));
    let lg = host(&(&valg << cntg));
    let lc = host(&(&valc << cntc));
    assert_eq!(lg, lc, "rconsume shl vs cpu");
    assert_eq!(lg, vec![1, 12, -40], "rconsume shl pinned");
    let rg = host(&(&valg >> rt::asarray((vec![1i32, 1, 1], &dg))));
    let rc = host(&(&valc >> rt::asarray((vec![1i32, 1, 1], &dc))));
    assert_eq!(rg, rc, "rconsume shr vs cpu (negative value sign-fills)");
    assert_eq!(host(&(1i32 << rt::asarray((vec![0i32, 4, 1], &dg)))), vec![1, 16, 2], "scalar shl owned");
    assert_eq!(host(&(-16i32 >> rt::asarray((vec![0i32, 1, 4], &dg)))), vec![-16, -8, -1], "scalar shr owned");

    // count boundaries under the masked rule (CPU debug build would panic
    // on an out-of-range shift, so these cells are pinned)
    let counts = || rt::asarray((vec![0i32, 1, 31, 32, 33, -1], &dg));
    let one = rt::asarray((vec![1i32, 1, 1, 1, 1, 1], &dg));
    // 1 << counts [0,1,31,32,33,-1] masks to [0,1,31,0,1,31]
    assert_eq!(host(&(one << counts())), vec![1, 2, i32::MIN, 1, 2, i32::MIN], "rconsume shl masked counts");
    // -1 >> any masked count stays -1 (31-bit arithmetic fill)
    let minus_one = rt::asarray((vec![-1i32, -1, -1, -1, -1, -1], &dg));
    assert_eq!(host(&(minus_one >> counts())), vec![-1, -1, -1, -1, -1, -1], "rconsume shr masked counts");

    // destination pointer reuse: the owned count tensor is consumed and
    // returned as the result; the borrowed value operand is untouched
    let valg2 = rt::asarray((vec![7i64, -7], &dg));
    let val_before = host(&valg2);
    let cnt_owned = rt::asarray((vec![1i64, 2], &dg));
    let result = &valg2 << cnt_owned;
    assert_eq!(host(&result), vec![14, -28], "destination reuse values");
    assert_eq!(host(&valg2), val_before, "value operand untouched");
    // the consumed tensor keeps its own storage identity as the output
    assert_eq!(result.size(), 2, "result is the owned destination");
}

/// Mixed-width right-consuming shifts (i32 value, i64 owned count): the
/// value must be cast to the destination width before shifting, so
/// destination-width counts (32, 40) stay defined. The public `>>`
/// operator cannot express this form (Rust `Shr` keeps the value's output
/// type), so the device traits are driven directly.
#[test]
fn core_rconsume_shift_mixed_width() {
    require_device!();
    let dg = DeviceCuda::new(0);

    // tensor method (`op_muta_refb`): count 32 would be UB for an `int`
    // shifted in its own width, but is ordinary for the i64 destination
    let val = rt::asarray((vec![5i32, -5], &dg));
    let cnt = rt::asarray((vec![32i64, 40], &dg));
    let (storage_a, la) = val.into_raw_parts();
    let (mut storage_b, lb) = cnt.into_raw_parts();
    OpRConsumeShrAPI::<i32, i64, _>::op_muta_refb(&dg, storage_b.raw_mut(), &lb, storage_a.raw(), &la).rstsr_unwrap();
    let result = Tensor::new(storage_b, lb);
    assert_eq!(host(&result), vec![0, -1], "shr mixed-width tensor form");

    // scalar-left method (`op_muta_numb`): scalar i32 value, i64 counts
    let cnt = rt::asarray((vec![32i64, 40, 63], &dg));
    let (mut storage_b, lb) = cnt.into_raw_parts();
    OpRConsumeShrAPI::<i32, i64, _>::op_muta_numb(&dg, storage_b.raw_mut(), &lb, 5i32).rstsr_unwrap();
    let result = Tensor::new(storage_b, lb);
    assert_eq!(host(&result), vec![0, 0, 0], "shr mixed-width scalar-left form");
}

/// The combined device markers (`DeviceNumAPI`, `DeviceComplexFloatAPI`)
/// admit every supported dtype (compile-time surface, static dimension).
#[test]
fn device_markers_cover_supported_dtypes() {
    require_device!();
    let dg = DeviceCuda::new(0);
    use crate::backend::dtype::CudaDType;
    fn assert_num<T>(d: &DeviceCuda)
    where
        T: num::Num + CudaDType,
        DeviceCuda: DeviceNumAPI<T, IxD> + DeviceNumAPI<T, Ix2>,
    {
        let _ = d;
    }
    fn assert_complex_float<T>(d: &DeviceCuda)
    where
        T: num::complex::ComplexFloat,
        DeviceCuda: DeviceComplexFloatAPI<T, Ix2> + DeviceComplexFloatAPI<T, IxD>,
    {
        let _ = d;
    }
    assert_num::<i8>(&dg);
    assert_num::<i16>(&dg);
    assert_num::<i32>(&dg);
    assert_num::<i64>(&dg);
    assert_num::<isize>(&dg);
    assert_num::<u8>(&dg);
    assert_num::<u16>(&dg);
    assert_num::<u32>(&dg);
    assert_num::<u64>(&dg);
    assert_num::<usize>(&dg);
    assert_num::<f32>(&dg);
    assert_num::<f64>(&dg);
    assert_num::<num::Complex<f32>>(&dg);
    assert_num::<num::Complex<f64>>(&dg);
    assert_num::<half::f16>(&dg);
    assert_num::<half::bf16>(&dg);
    assert_complex_float::<f32>(&dg);
    assert_complex_float::<f64>(&dg);
    assert_complex_float::<num::Complex<f32>>(&dg);
    assert_complex_float::<num::Complex<f64>>(&dg);

    // the marker is usable as a generic bound on real code paths
    fn fill_generic<T>(device: &DeviceCuda, v: T) -> Tensor<T, DeviceCuda>
    where
        T: Clone + num::Num + Send + Sync + 'static + CudaDType,
        DeviceCuda: DeviceNumAPI<T>,
    {
        rt::full(([2, 3], v, device))
    }
    let _ = fill_generic::<f64>(&dg, 1.5);
    let _ = fill_generic::<num::Complex<f64>>(&dg, num::Complex::new(1.0, -1.0));
}

// ---- promoted real special functions: atan2, copysign, hypot, nextafter ----

fn ulp_f32_distance(a: f32, b: f32) -> u32 {
    let key = |x: f32| -> i32 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            (i32::MIN).wrapping_sub(bits)
        } else {
            bits
        }
    };
    key(a).abs_diff(key(b))
}

fn ulp_f64_distance(a: f64, b: f64) -> u64 {
    let key = |x: f64| -> i64 {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            (i64::MIN).wrapping_sub(bits)
        } else {
            bits
        }
    };
    key(a).abs_diff(key(b))
}

fn assert_ulp_f32(actual: &[f32], expected: &[f32], cap: u32, message: &str) {
    assert_eq!(actual.len(), expected.len(), "{message}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{message}[{index}]: expected NaN, got {a:e}");
        } else if e.is_infinite() || *e == 0.0 {
            assert_eq!(a.to_bits(), e.to_bits(), "{message}[{index}]: special/zero bits ({a:e} vs {e:e})");
        } else {
            assert!(a.is_finite(), "{message}[{index}]: expected finite near {e:e}, got {a:e}");
            let d = ulp_f32_distance(*a, *e);
            assert!(d <= cap, "{message}[{index}]: ULP {d} > {cap} ({a:e} vs {e:e})");
        }
    }
}

fn assert_ulp_f64(actual: &[f64], expected: &[f64], cap: u64, message: &str) {
    assert_eq!(actual.len(), expected.len(), "{message}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{message}[{index}]: expected NaN, got {a:e}");
        } else if e.is_infinite() || *e == 0.0 {
            assert_eq!(a.to_bits(), e.to_bits(), "{message}[{index}]: special/zero bits ({a:e} vs {e:e})");
        } else {
            assert!(a.is_finite(), "{message}[{index}]: expected finite near {e:e}, got {a:e}");
            let d = ulp_f64_distance(*a, *e);
            assert!(d <= cap, "{message}[{index}]: ULP {d} > {cap} ({a:e} vs {e:e})");
        }
    }
}

fn assert_raw_bits_f32(actual: &[f32], expected: &[u32], message: &str) {
    let got: Vec<u32> = actual.iter().map(|x| x.to_bits()).collect();
    assert_eq!(got, expected, "{message}");
}

fn assert_raw_bits_f64(actual: &[f64], expected: &[u64], message: &str) {
    let got: Vec<u64> = actual.iter().map(|x| x.to_bits()).collect();
    assert_eq!(got, expected, "{message}");
}

fn assert_same_raw_bits_f32(actual: &[f32], expected: &[f32], message: &str) {
    let got: Vec<u32> = actual.iter().map(|x| x.to_bits()).collect();
    let want: Vec<u32> = expected.iter().map(|x| x.to_bits()).collect();
    assert_eq!(got, want, "{message}");
}

/// Compile-time check of the promoting output type exposed by each device trait.
#[duplicate_item(
    Op assert_tout;
    [OpATan2API] [assert_atan2_tout];
    [OpCopySignAPI] [assert_copysign_tout];
    [OpHypotAPI] [assert_hypot_tout];
    [OpNextAfterAPI] [assert_nextafter_tout];
)]
fn assert_tout<TA, TB, TC>()
where
    DeviceCuda: Op<TA, TB, IxD, TOut = TC>,
{
}

/// Direct trait launches (planned, contiguous) for mixed operand types and all
/// three operand-role forms.
#[duplicate_item(
    Op refa_refb;
    [OpATan2API] [direct_atan2_values];
    [OpCopySignAPI] [direct_copysign_values];
    [OpHypotAPI] [direct_hypot_values];
    [OpNextAfterAPI] [direct_nextafter_values];
)]
fn refa_refb<TA, TB, TC>(device: &DeviceCuda, a: &[TA], b: &[TB]) -> Vec<TC>
where
    TA: crate::backend::dtype::CudaDType,
    TB: crate::backend::dtype::CudaDType,
    TC: crate::backend::dtype::CudaDType,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + Op<TA, TB, IxD, TOut = TC>,
{
    let a = rt::asarray((a.to_vec(), device));
    let b = rt::asarray((b.to_vec(), device));
    let layout = a.layout().clone();
    let mut storage = <DeviceCuda as DeviceCreationAnyAPI<TC>>::uninit_impl(device, a.size()).rstsr_unwrap();
    Op::<TA, TB, IxD>::op_mutc_refa_refb(device, storage.raw_mut(), &layout, a.raw(), a.layout(), b.raw(), b.layout())
        .rstsr_unwrap();
    // SAFETY: the device op wrote every element of the fresh output layout.
    let storage = unsafe { <DeviceCuda as DeviceCreationAnyAPI<TC>>::assume_init_impl(storage) }.rstsr_unwrap();
    host(&Tensor::new(storage, layout))
}

#[duplicate_item(
    Op refa_numb;
    [OpATan2API] [direct_atan2_scalar_rhs_values];
    [OpCopySignAPI] [direct_copysign_scalar_rhs_values];
    [OpHypotAPI] [direct_hypot_scalar_rhs_values];
    [OpNextAfterAPI] [direct_nextafter_scalar_rhs_values];
)]
fn refa_numb<TA, TB, TC>(device: &DeviceCuda, a: &[TA], b: TB) -> Vec<TC>
where
    TA: crate::backend::dtype::CudaDType,
    TB: crate::backend::dtype::CudaDType,
    TC: crate::backend::dtype::CudaDType,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + Op<TA, TB, IxD, TOut = TC>,
{
    let a = rt::asarray((a.to_vec(), device));
    let layout = a.layout().clone();
    let mut storage = <DeviceCuda as DeviceCreationAnyAPI<TC>>::uninit_impl(device, a.size()).rstsr_unwrap();
    Op::<TA, TB, IxD>::op_mutc_refa_numb(device, storage.raw_mut(), &layout, a.raw(), a.layout(), b).rstsr_unwrap();
    // SAFETY: the device op wrote every element of the fresh output layout.
    let storage = unsafe { <DeviceCuda as DeviceCreationAnyAPI<TC>>::assume_init_impl(storage) }.rstsr_unwrap();
    host(&Tensor::new(storage, layout))
}

#[duplicate_item(
    Op numa_refb;
    [OpATan2API] [direct_atan2_scalar_lhs_values];
    [OpCopySignAPI] [direct_copysign_scalar_lhs_values];
    [OpHypotAPI] [direct_hypot_scalar_lhs_values];
    [OpNextAfterAPI] [direct_nextafter_scalar_lhs_values];
)]
fn numa_refb<TA, TB, TC>(device: &DeviceCuda, a: TA, b: &[TB]) -> Vec<TC>
where
    TA: crate::backend::dtype::CudaDType,
    TB: crate::backend::dtype::CudaDType,
    TC: crate::backend::dtype::CudaDType,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + Op<TA, TB, IxD, TOut = TC>,
{
    let b = rt::asarray((b.to_vec(), device));
    let layout = b.layout().clone();
    let mut storage = <DeviceCuda as DeviceCreationAnyAPI<TC>>::uninit_impl(device, b.size()).rstsr_unwrap();
    Op::<TA, TB, IxD>::op_mutc_numa_refb(device, storage.raw_mut(), &layout, a, b.raw(), b.layout()).rstsr_unwrap();
    // SAFETY: the device op wrote every element of the fresh output layout.
    let storage = unsafe { <DeviceCuda as DeviceCreationAnyAPI<TC>>::assume_init_impl(storage) }.rstsr_unwrap();
    host(&Tensor::new(storage, layout))
}

#[test]
fn new_ops_special_promotion_direct_traits() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // Output dtypes: same-type floats keep their width; integer-only and
    // bool/integer operands widen to f64; f32 x i16 stays f32; f32 x i32,
    // f32 x isize/usize widen to f64; mixed f32/f64 widens to f64 both ways.
    assert_atan2_tout::<f32, f32, f32>();
    assert_atan2_tout::<f64, f64, f64>();
    assert_atan2_tout::<f32, f64, f64>();
    assert_atan2_tout::<f64, f32, f64>();
    assert_atan2_tout::<i16, i32, f64>();
    assert_atan2_tout::<i32, u32, f64>();
    assert_atan2_tout::<f32, i32, f64>();
    assert_atan2_tout::<i32, f32, f64>();
    assert_atan2_tout::<f32, i16, f32>();
    assert_atan2_tout::<bool, i16, f64>();
    assert_atan2_tout::<bool, f32, f32>();
    assert_atan2_tout::<isize, i64, f64>();
    assert_atan2_tout::<usize, u64, f64>();
    assert_atan2_tout::<f32, usize, f64>();
    assert_atan2_tout::<i64, isize, f64>();
    assert_atan2_tout::<u32, f32, f64>();
    assert_copysign_tout::<f32, f32, f32>();
    assert_copysign_tout::<f64, f64, f64>();
    assert_copysign_tout::<f32, f64, f64>();
    assert_copysign_tout::<f64, f32, f64>();
    assert_copysign_tout::<i16, i32, f64>();
    assert_copysign_tout::<i32, u32, f64>();
    assert_copysign_tout::<f32, i32, f64>();
    assert_copysign_tout::<f32, i16, f32>();
    assert_copysign_tout::<bool, i16, f64>();
    assert_copysign_tout::<isize, i64, f64>();
    assert_copysign_tout::<usize, u64, f64>();
    assert_copysign_tout::<usize, f32, f64>();
    assert_copysign_tout::<f64, i64, f64>();
    assert_copysign_tout::<f64, isize, f64>();
    assert_hypot_tout::<f32, f32, f32>();
    assert_hypot_tout::<f64, f64, f64>();
    assert_hypot_tout::<f32, f64, f64>();
    assert_hypot_tout::<f64, f32, f64>();
    assert_hypot_tout::<i16, i32, f64>();
    assert_hypot_tout::<i32, u32, f64>();
    assert_hypot_tout::<f32, i32, f64>();
    assert_hypot_tout::<i32, f32, f64>();
    assert_hypot_tout::<f32, i16, f32>();
    assert_hypot_tout::<bool, i16, f64>();
    assert_hypot_tout::<isize, i64, f64>();
    assert_hypot_tout::<usize, u64, f64>();
    assert_hypot_tout::<usize, f32, f64>();
    assert_nextafter_tout::<f32, f32, f32>();
    assert_nextafter_tout::<f64, f64, f64>();
    assert_nextafter_tout::<f32, f64, f64>();
    assert_nextafter_tout::<f64, f32, f64>();
    assert_nextafter_tout::<i16, i32, f64>();
    assert_nextafter_tout::<i32, u32, f64>();
    assert_nextafter_tout::<f32, i32, f64>();
    assert_nextafter_tout::<i32, f32, f64>();
    assert_nextafter_tout::<f32, i16, f32>();
    assert_nextafter_tout::<bool, i16, f64>();
    assert_nextafter_tout::<isize, i64, f64>();
    assert_nextafter_tout::<usize, u64, f64>();
    assert_nextafter_tout::<f64, i64, f64>();
    assert_nextafter_tout::<f64, isize, f64>();

    // atan2: noncommutative roles; f32 x i32 promotes to f64.
    let a = rt::asarray((vec![1.0f32, -2.0], &dc));
    let b = rt::asarray((vec![2i32, 3], &dc));
    let want: Vec<f64> = host(&rt::atan2(&a, &b));
    assert_ulp_f64(
        &direct_atan2_values::<f32, i32, f64>(&dg, &[1.0, -2.0], &[2, 3]),
        &want,
        2,
        "direct atan2 refa/refb",
    );
    let want: Vec<f64> = host(&rt::atan2(&a, 2i32));
    assert_ulp_f64(
        &direct_atan2_scalar_rhs_values::<f32, i32, f64>(&dg, &[1.0, -2.0], 2),
        &want,
        2,
        "direct atan2 scalar-rhs",
    );
    let want: Vec<f64> = host(&rt::atan2(1.0f32, &b));
    assert_ulp_f64(
        &direct_atan2_scalar_lhs_values::<f32, i32, f64>(&dg, 1.0, &[2, 3]),
        &want,
        2,
        "direct atan2 scalar-lhs",
    );

    // copysign: role reversal matters and NaN payload/sign bits are exact.
    assert_raw_bits_f32(
        &direct_copysign_values::<i16, f32, f32>(&dg, &[-2, 3, 0], &[1.0, -1.0, -0.0]),
        &[0x4000_0000, 0xc040_0000, 0x8000_0000],
        "direct copysign refa/refb",
    );
    assert_raw_bits_f32(
        &direct_copysign_scalar_rhs_values::<i16, f32, f32>(&dg, &[-2, 3, 0], -1.0),
        &[0xc000_0000, 0xc040_0000, 0x8000_0000],
        "direct copysign scalar-rhs",
    );
    assert_raw_bits_f32(
        &direct_copysign_scalar_lhs_values::<i16, f32, f32>(&dg, -3, &[1.0, -1.0, -0.0]),
        &[0x4040_0000, 0xc040_0000, 0xc040_0000],
        "direct copysign scalar-lhs",
    );

    // hypot: symmetric finite values, u32 x f32 -> f64.
    assert_ulp_f64(
        &direct_hypot_values::<u32, f32, f64>(&dg, &[3, 5, 0], &[4.0, 12.0, -0.0]),
        &[5.0, 13.0, 0.0],
        4,
        "direct hypot refa/refb",
    );
    assert_ulp_f64(
        &direct_hypot_scalar_rhs_values::<u32, f32, f64>(&dg, &[3, 0], 4.0),
        &[5.0, 4.0],
        4,
        "direct hypot scalar-rhs",
    );
    assert_ulp_f64(
        &direct_hypot_scalar_lhs_values::<u32, f32, f64>(&dg, 3, &[4.0, 0.0]),
        &[5.0, 3.0],
        4,
        "direct hypot scalar-lhs",
    );

    // nextafter: exact bits, f64 x i64 (full 64-bit scalar payloads).
    assert_raw_bits_f64(
        &direct_nextafter_values::<f64, i64, f64>(&dg, &[1.0, 2.0], &[2, 0]),
        &[0x3ff0_0000_0000_0001, 0x3fff_ffff_ffff_ffff],
        "direct nextafter refa/refb",
    );
    assert_raw_bits_f64(
        &direct_nextafter_scalar_rhs_values::<f64, i64, f64>(&dg, &[1.0, 2.0], 1i64 << 40),
        &[0x3ff0_0000_0000_0001, 0x4000_0000_0000_0001],
        "direct nextafter scalar-rhs",
    );
    assert_raw_bits_f64(
        &direct_nextafter_scalar_lhs_values::<i64, f64, f64>(&dg, 1i64 << 40, &[f64::INFINITY, 0.0]),
        &[0x4270_0000_0000_0001, 0x426f_ffff_ffff_ffff],
        "direct nextafter scalar-lhs",
    );
}

#[test]
fn new_ops_special_methods_and_scalar_roles() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let av = vec![1.0f64, -2.0, 0.5, 3.0, -0.0, 0.0];
    let bv = vec![2.0f64, 3.0, -1.0, 0.0, -0.0, 1.0];
    let a = rt::asarray((av.clone(), &dg));
    let b = rt::asarray((bv.clone(), &dg));
    let ac = rt::asarray((av, &dc));
    let bc = rt::asarray((bv, &dc));

    let out: Tensor<f64, _, _> = rt::atan2(&a, &b);
    assert_ulp_f64(&host(&out), &host(&rt::atan2(&ac, &bc)), 2, "atan2 method ref/ref");
    let out: Tensor<f64, _, _> = rt::atan2(&a, 2.0f64);
    assert_ulp_f64(&host(&out), &host(&rt::atan2(&ac, 2.0f64)), 2, "atan2 method ref/scalar");
    let out: Tensor<f64, _, _> = rt::atan2(2.0f64, &b);
    assert_ulp_f64(&host(&out), &host(&rt::atan2(2.0f64, &bc)), 2, "atan2 method scalar/ref");

    let out: Tensor<f64, _, _> = rt::hypot(&a, &b);
    assert_ulp_f64(&host(&out), &host(&rt::hypot(&ac, &bc)), 4, "hypot method ref/ref");
    let out: Tensor<f64, _, _> = rt::hypot(&a, 2.0f64);
    assert_ulp_f64(&host(&out), &host(&rt::hypot(&ac, 2.0f64)), 4, "hypot method ref/scalar");
    let out: Tensor<f64, _, _> = rt::hypot(2.0f64, &b);
    assert_ulp_f64(&host(&out), &host(&rt::hypot(2.0f64, &bc)), 4, "hypot method scalar/ref");

    let out: Tensor<f64, _, _> = rt::copysign(&a, &b);
    assert_f64_bits(&host(&out), &host(&rt::copysign(&ac, &bc)), "copysign method ref/ref");
    let out: Tensor<f64, _, _> = rt::copysign(&a, -0.0f64);
    assert_f64_bits(&host(&out), &host(&rt::copysign(&ac, -0.0f64)), "copysign method ref/scalar");
    let out: Tensor<f64, _, _> = rt::copysign(-0.0f64, &b);
    assert_f64_bits(&host(&out), &host(&rt::copysign(-0.0f64, &bc)), "copysign method scalar/ref");

    let out: Tensor<f64, _, _> = rt::nextafter(&a, &b);
    assert_f64_bits(&host(&out), &host(&rt::nextafter(&ac, &bc)), "nextafter method ref/ref");
    let out: Tensor<f64, _, _> = rt::nextafter(&a, 2.0f64);
    assert_f64_bits(&host(&out), &host(&rt::nextafter(&ac, 2.0f64)), "nextafter method ref/scalar");
    let out: Tensor<f64, _, _> = rt::nextafter(2.0f64, &b);
    assert_f64_bits(&host(&out), &host(&rt::nextafter(2.0f64, &bc)), "nextafter method scalar/ref");

    // >32-bit scalar payloads: sign/magnitude must survive the conversion.
    let s = (1i64 << 40) as f64;
    let scaled = rt::asarray((vec![3.0 * s, -3.0 * s], &dg));
    let out: Tensor<f64, _, _> = rt::atan2(&scaled, 3i64 << 40);
    assert_ulp_f64(
        &host(&out),
        &[std::f64::consts::FRAC_PI_4, -std::f64::consts::FRAC_PI_4],
        2,
        "atan2 f64 tensor / i64 scalar",
    );
    let out: Tensor<f64, _, _> = rt::atan2(3i64 << 40, &scaled);
    assert_ulp_f64(
        &host(&out),
        &[std::f64::consts::FRAC_PI_4, f64::from_bits(0x4002_d97c_7f33_21d2)],
        2,
        "atan2 i64 scalar / f64 tensor",
    );
    let out: Tensor<f64, _, _> = rt::hypot(&scaled, 4i64 << 40);
    assert_ulp_f64(&host(&out), &[5.0 * s, 5.0 * s], 4, "hypot f64 tensor / i64 scalar");
    let out: Tensor<f64, _, _> = rt::hypot(4i64 << 40, &scaled);
    assert_ulp_f64(&host(&out), &[5.0 * s, 5.0 * s], 4, "hypot i64 scalar / f64 tensor");
    let out: Tensor<f64, _, _> = rt::copysign(&scaled, -(1i64 << 40));
    assert_raw_bits_f64(
        &host(&out),
        &[(-3.0 * s).to_bits(), (-3.0 * s).to_bits()],
        "copysign f64 tensor / negative i64 scalar",
    );
    let out: Tensor<f64, _, _> = rt::copysign(-(1i64 << 40), &rt::asarray((vec![1.0f64, -1.0], &dg)));
    assert_raw_bits_f64(&host(&out), &[s.to_bits(), (-s).to_bits()], "copysign negative i64 scalar / f64 tensor");
    let one = rt::asarray((vec![1.0f32], &dg));
    let out: Tensor<f64, _, _> = rt::hypot(&one, usize::MAX);
    assert_raw_bits_f64(&host(&out), &[0x43f0_0000_0000_0000], "hypot f32 tensor / usize scalar");
    let out: Tensor<f64, _, _> = rt::hypot(isize::MIN, &one);
    assert_raw_bits_f64(&host(&out), &[0x43e0_0000_0000_0000], "hypot isize scalar / f32 tensor");
    let us = (1usize << 40) + 12_345;
    let out: Tensor<f64, _, _> = rt::copysign(us, &rt::asarray((vec![-1.0f32, 1.0], &dg)));
    assert_raw_bits_f64(
        &host(&out),
        &[(-(us as f64)).to_bits(), (us as f64).to_bits()],
        "copysign usize scalar / f32 tensor",
    );

    // nextafter scalar widths and signed zero/FTZ boundary.
    let x = rt::asarray((vec![(1i64 << 40) as f64], &dg));
    let out: Tensor<f64, _, _> = rt::nextafter(&x, (1i64 << 40) + (1i64 << 20));
    assert_raw_bits_f64(&host(&out), &[0x4270_0000_0000_0001], "nextafter f64 tensor / i64 scalar");
    let out: Tensor<f64, _, _> = rt::nextafter(1i64 << 40, &rt::asarray((vec![f64::INFINITY, 0.0], &dg)));
    assert_raw_bits_f64(
        &host(&out),
        &[0x4270_0000_0000_0001, 0x426f_ffff_ffff_ffff],
        "nextafter i64 scalar / f64 tensor",
    );
    let out: Tensor<f64, _, _> = rt::nextafter(&rt::asarray((vec![0.0f64], &dg)), 1usize << 40);
    assert_raw_bits_f64(&host(&out), &[1], "nextafter f64 tensor / usize scalar");
    let out: Tensor<f64, _, _> = rt::nextafter(0.0f64, &rt::asarray((vec![-(1isize << 40)], &dg)));
    assert_raw_bits_f64(&host(&out), &[0x8000_0000_0000_0001], "nextafter f64 scalar / isize tensor");
    let out: Tensor<f64, _, _> = rt::nextafter(&rt::asarray((vec![0.0f32, -0.0], &dg)), -1i32);
    assert_raw_bits_f64(
        &host(&out),
        &[0x8000_0000_0000_0001, 0x8000_0000_0000_0001],
        "nextafter f32 tensor / i32 scalar",
    );

    // Zero/subnormal/min-normal exact bits on the device (FTZ-sensitive).
    let x = rt::asarray((vec![0.0f32, -0.0, f32::from_bits(1), f32::from_bits(0x8000_0001), f32::MIN_POSITIVE], &dg));
    let y = rt::asarray((vec![0.0f32, 0.0, 1.0, -1.0, 0.0], &dg));
    let out: Tensor<f32, _, _> = rt::nextafter(&x, &y);
    assert_raw_bits_f32(&host(&out), &[0, 0, 2, 0x8000_0002, 0x007f_ffff], "nextafter f32 zero/subnormal/min-normal");
    let x = rt::asarray((
        vec![0.0f64, -0.0, f64::from_bits(1), f64::from_bits(0x8000_0000_0000_0001), f64::MIN_POSITIVE],
        &dg,
    ));
    let y = rt::asarray((vec![0.0f64, 0.0, 1.0, -1.0, 0.0], &dg));
    let out: Tensor<f64, _, _> = rt::nextafter(&x, &y);
    assert_raw_bits_f64(
        &host(&out),
        &[0, 0, 2, 0x8000_0000_0000_0002, 0x000f_ffff_ffff_ffff],
        "nextafter f64 zero/subnormal/min-normal",
    );

    // isize/usize tensor aliases through the public methods.
    let u = rt::asarray((vec![3usize, 5], &dg));
    let i = rt::asarray((vec![4i64, 12], &dg));
    let uc = rt::asarray((vec![3usize, 5], &dc));
    let ic = rt::asarray((vec![4i64, 12], &dc));
    let out: Tensor<f64, _, _> = rt::hypot(&u, &i);
    assert_ulp_f64(&host(&out), &[5.0, 13.0], 4, "hypot usize/i64");
    let out: Tensor<f64, _, _> = rt::atan2(&u, &i);
    assert_ulp_f64(&host(&out), &host(&rt::atan2(&uc, &ic)), 2, "atan2 usize/i64");
    let out: Tensor<f64, _, _> = rt::copysign(&i, &u);
    assert_f64_bits(&host(&out), &host(&rt::copysign(&ic, &uc)), "copysign i64/usize");
    let isz = rt::asarray((vec![3isize, 5], &dg));
    let out: Tensor<f64, _, _> = rt::hypot(&isz, &i);
    assert_ulp_f64(&host(&out), &[5.0, 13.0], 4, "hypot isize/i64");
    let out: Tensor<f64, _, _> =
        rt::nextafter(&rt::asarray((vec![1i64, 2], &dg)), &rt::asarray((vec![2isize, 0], &dg)));
    assert_raw_bits_f64(&host(&out), &[0x3ff0_0000_0000_0001, 0x3fff_ffff_ffff_ffff], "nextafter i64/isize");
}

#[test]
fn new_ops_special_planned_generic_cache_roles() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let p_i16: Vec<i16> = (0..24).map(|i| (i as i16 % 7) - 3).collect();
    let p_i32: Vec<i32> = (0..24).map(|i| ((i * 5) % 11) - 5).collect();
    let p_f32: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 5.0).collect();
    let p_f32_b: Vec<f32> = (0..24).map(|i| (i as f32 * 0.5 - 4.0) * if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
    let p_f64: Vec<f64> = (0..24).map(|i| i as f64 * 0.25 - 3.0).collect();
    let p_f64_b: Vec<f64> = (0..24).map(|i| (i as f64 * 0.125 - 2.0) * if i % 2 == 0 { -1.0 } else { 1.0 }).collect();

    // Planned calls with the same f64 output but distinct input types/roles,
    // interleaved with a genuine Generic rank-5 layout.
    let got: Tensor<f64, _, _> = rt::atan2(&rt::asarray((p_i16.clone(), &dg)), &rt::asarray((p_i32.clone(), &dg)));
    let want: Tensor<f64, _, _> = rt::atan2(&rt::asarray((p_i16.clone(), &dc)), &rt::asarray((p_i32.clone(), &dc)));
    assert_ulp_f64(&host(&got), &host(&want), 2, "planned atan2 i16/i32 before generic");

    let got: Tensor<f64, _, _> = rt::hypot(&rt::asarray((p_f32.clone(), &dg)), &rt::asarray((p_i32.clone(), &dg)));
    let want: Tensor<f64, _, _> = rt::hypot(&rt::asarray((p_f32.clone(), &dc)), &rt::asarray((p_i32.clone(), &dc)));
    assert_ulp_f64(&host(&got), &host(&want), 4, "planned hypot f32/i32");

    let got: Tensor<f64, _, _> = rt::copysign(&rt::asarray((p_f64.clone(), &dg)), &rt::asarray((p_f64_b.clone(), &dg)));
    let want: Tensor<f64, _, _> =
        rt::copysign(&rt::asarray((p_f64.clone(), &dc)), &rt::asarray((p_f64_b.clone(), &dc)));
    assert_f64_bits(&host(&got), &host(&want), "planned copysign f64/f64");

    let got: Tensor<f64, _, _> =
        rt::nextafter(&rt::asarray((p_f64.clone(), &dg)), &rt::asarray((p_f64_b.clone(), &dg)));
    let want: Tensor<f64, _, _> =
        rt::nextafter(&rt::asarray((p_f64.clone(), &dc)), &rt::asarray((p_f64_b.clone(), &dc)));
    assert_f64_bits(&host(&got), &host(&want), "planned nextafter f64/f64");

    let got: Tensor<f64, _, _> = rt::atan2(&rt::asarray((p_i16.clone(), &dg)), 2i32);
    let want: Tensor<f64, _, _> = rt::atan2(&rt::asarray((p_i16.clone(), &dc)), 2i32);
    assert_ulp_f64(&host(&got), &host(&want), 2, "planned atan2 scalar-rhs");
    let got: Tensor<f64, _, _> = rt::nextafter(&rt::asarray((p_f64.clone(), &dg)), 1i64 << 40);
    let want: Tensor<f64, _, _> = rt::nextafter(&rt::asarray((p_f64.clone(), &dc)), 1i64 << 40);
    assert_f64_bits(&host(&got), &host(&want), "planned nextafter scalar-rhs");

    // Genuine Generic layout: reversed non-singleton strides on rank 5
    // ([2,3,2,3,2], strides [1,2,6,12,36]); pinned by the planner unit test.
    let q_i16: Vec<i16> = (0..72).map(|i| (i as i16 % 9) - 4).collect();
    let q_i32: Vec<i32> = (0..72).map(|i| ((i * 5) % 11) - 5).collect();
    let q_f32: Vec<f32> = (0..72).map(|i| i as f32 * 0.25 - 8.0).collect();
    let q_f64: Vec<f64> = (0..72).map(|i| i as f64 * 0.125 - 4.0).collect();
    let q_f64_b: Vec<f64> = (0..72).map(|i| i as f64 * 0.25 - 5.0).collect();
    let shape = [2, 3, 2, 3, 2];
    let perm = (4, 3, 2, 1, 0);
    macro_rules! generic {
        ($values:expr, $dev:expr) => {
            rt::asarray(($values, $dev)).into_shape(shape).into_permute_dims(perm)
        };
    }
    let gi16 = generic!(q_i16.clone(), &dg);
    let gi32 = generic!(q_i32.clone(), &dg);
    let gf32 = generic!(q_f32.clone(), &dg);
    let gf64 = generic!(q_f64.clone(), &dg);
    let gf64b = generic!(q_f64_b.clone(), &dg);
    let ci16 = generic!(q_i16.clone(), &dc);
    let ci32 = generic!(q_i32.clone(), &dc);
    let cf32 = generic!(q_f32.clone(), &dc);
    let cf64 = generic!(q_f64.clone(), &dc);
    let cf64b = generic!(q_f64_b.clone(), &dc);

    assert_ulp_f64(
        &host_flat!(rt::atan2(&gi16, &gi32)),
        &host_flat!(rt::atan2(&ci16, &ci32)),
        2,
        "generic atan2 i16/i32",
    );
    assert_ulp_f64(
        &host_flat!(rt::hypot(&gf32, &gi32)),
        &host_flat!(rt::hypot(&cf32, &ci32)),
        4,
        "generic hypot f32/i32",
    );
    assert_f64_bits(
        &host_flat!(rt::copysign(&gf64, &gf64b)),
        &host_flat!(rt::copysign(&cf64, &cf64b)),
        "generic copysign f64/f64",
    );
    assert_f64_bits(
        &host_flat!(rt::nextafter(&gf64, &gf64b)),
        &host_flat!(rt::nextafter(&cf64, &cf64b)),
        "generic nextafter f64/f64",
    );
    assert_ulp_f64(
        &host_flat!(rt::atan2(&gf64, 1i64 << 40)),
        &host_flat!(rt::atan2(&cf64, 1i64 << 40)),
        2,
        "generic atan2 scalar-rhs",
    );
    assert_f64_bits(
        &host_flat!(rt::nextafter(1i64 << 40, &gf64)),
        &host_flat!(rt::nextafter(1i64 << 40, &cf64)),
        "generic nextafter scalar-lhs",
    );

    // Back to planned after generic; same output dtype but different inputs.
    let got: Tensor<f64, _, _> = rt::atan2(&rt::asarray((p_f64.clone(), &dg)), &rt::asarray((p_f64_b.clone(), &dg)));
    let want: Tensor<f64, _, _> = rt::atan2(&rt::asarray((p_f64.clone(), &dc)), &rt::asarray((p_f64_b.clone(), &dc)));
    assert_ulp_f64(&host(&got), &host(&want), 2, "planned atan2 f64/f64 after generic");
    let got: Tensor<f64, _, _> = rt::hypot(2i32, &rt::asarray((p_i16.clone(), &dg)));
    let want: Tensor<f64, _, _> = rt::hypot(2i32, &rt::asarray((p_i16.clone(), &dc)));
    assert_ulp_f64(&host(&got), &host(&want), 4, "planned hypot scalar-lhs after generic");
    let got: Tensor<f32, _, _> = rt::copysign(&rt::asarray((p_i16.clone(), &dg)), &rt::asarray((p_f32.clone(), &dg)));
    let want: Tensor<f32, _, _> = rt::copysign(&rt::asarray((p_i16.clone(), &dc)), &rt::asarray((p_f32.clone(), &dc)));
    assert_same_raw_bits_f32(&host(&got), &host(&want), "planned copysign i16/f32 after generic");
    let got: Tensor<f32, _, _> =
        rt::nextafter(&rt::asarray((p_f32.clone(), &dg)), &rt::asarray((p_f32_b.clone(), &dg)));
    let want: Tensor<f32, _, _> =
        rt::nextafter(&rt::asarray((p_f32.clone(), &dc)), &rt::asarray((p_f32_b.clone(), &dc)));
    assert_same_raw_bits_f32(&host(&got), &host(&want), "planned nextafter f32/f32 after generic");
}

#[test]
fn new_ops_special_atan2_hypot_values() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // atan2: signed zeros are exact; special angles stay within ULP caps.
    let x = rt::asarray((vec![0.0f32, -0.0, 0.0, -0.0], &dg));
    let y = rt::asarray((vec![0.0f32, 0.0, 1.0, 1.0], &dg));
    let out: Tensor<f32, _, _> = rt::atan2(&x, &y);
    assert_ulp_f32(&host(&out), &[0.0, -0.0, 0.0, -0.0], 4, "atan2 f32 zero signs");
    let x = rt::asarray((vec![0.0f32, -0.0, 1.0, -1.0], &dg));
    let y = rt::asarray((vec![-1.0f32, -1.0, 0.0, 0.0], &dg));
    let out: Tensor<f32, _, _> = rt::atan2(&x, &y);
    assert_ulp_f32(
        &host(&out),
        &[std::f32::consts::PI, -std::f32::consts::PI, std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2],
        4,
        "atan2 f32 special angles",
    );
    let x = rt::asarray((
        vec![f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0, 1.0, -1.0],
        &dg,
    ));
    let y = rt::asarray((
        vec![1.0f32, 1.0, -1.0, -1.0, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY],
        &dg,
    ));
    let out: Tensor<f32, _, _> = rt::atan2(&x, &y);
    assert_ulp_f32(
        &host(&out),
        &[
            std::f32::consts::FRAC_PI_2,
            -std::f32::consts::FRAC_PI_2,
            std::f32::consts::FRAC_PI_2,
            -std::f32::consts::FRAC_PI_2,
            0.0,
            -0.0,
            std::f32::consts::PI,
            -std::f32::consts::PI,
        ],
        4,
        "atan2 f32 infinities",
    );
    let x = rt::asarray((vec![f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY], &dg));
    let y = rt::asarray((vec![f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY], &dg));
    let out: Tensor<f32, _, _> = rt::atan2(&x, &y);
    let three_pi_over_4 = f32::from_bits(0x4016_cbe4);
    assert_ulp_f32(
        &host(&out),
        &[std::f32::consts::FRAC_PI_4, -std::f32::consts::FRAC_PI_4, three_pi_over_4, -three_pi_over_4],
        4,
        "atan2 f32 inf/inf",
    );
    let x = rt::asarray((vec![f32::NAN, 1.0, f32::INFINITY, -0.0, f32::NAN], &dg));
    let y = rt::asarray((vec![1.0f32, f32::NAN, f32::NAN, f32::NAN, -0.0], &dg));
    let out: Tensor<f32, _, _> = rt::atan2(&x, &y);
    assert_ulp_f32(&host(&out), &[f32::NAN; 5], 4, "atan2 f32 NaN class");

    let x = rt::asarray((vec![0.0f64, -0.0, 0.0, -0.0], &dg));
    let y = rt::asarray((vec![0.0f64, 0.0, 1.0, 1.0], &dg));
    let out: Tensor<f64, _, _> = rt::atan2(&x, &y);
    assert_ulp_f64(&host(&out), &[0.0, -0.0, 0.0, -0.0], 2, "atan2 f64 zero signs");
    let x = rt::asarray((vec![0.0f64, -0.0, 1.0, -1.0], &dg));
    let y = rt::asarray((vec![-1.0f64, -1.0, 0.0, 0.0], &dg));
    let out: Tensor<f64, _, _> = rt::atan2(&x, &y);
    assert_ulp_f64(
        &host(&out),
        &[std::f64::consts::PI, -std::f64::consts::PI, std::f64::consts::FRAC_PI_2, -std::f64::consts::FRAC_PI_2],
        2,
        "atan2 f64 special angles",
    );
    let x = rt::asarray((
        vec![f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, 1.0, -1.0, 1.0, -1.0],
        &dg,
    ));
    let y = rt::asarray((
        vec![1.0f64, 1.0, -1.0, -1.0, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
        &dg,
    ));
    let out: Tensor<f64, _, _> = rt::atan2(&x, &y);
    assert_ulp_f64(
        &host(&out),
        &[
            std::f64::consts::FRAC_PI_2,
            -std::f64::consts::FRAC_PI_2,
            std::f64::consts::FRAC_PI_2,
            -std::f64::consts::FRAC_PI_2,
            0.0,
            -0.0,
            std::f64::consts::PI,
            -std::f64::consts::PI,
        ],
        2,
        "atan2 f64 infinities",
    );
    let x = rt::asarray((vec![f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY], &dg));
    let y = rt::asarray((vec![f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], &dg));
    let out: Tensor<f64, _, _> = rt::atan2(&x, &y);
    let three_pi_over_4 = f64::from_bits(0x4002_d97c_7f33_21d2);
    assert_ulp_f64(
        &host(&out),
        &[std::f64::consts::FRAC_PI_4, -std::f64::consts::FRAC_PI_4, three_pi_over_4, -three_pi_over_4],
        2,
        "atan2 f64 inf/inf",
    );
    let x = rt::asarray((vec![f64::NAN, 1.0, f64::INFINITY, -0.0, f64::NAN], &dg));
    let y = rt::asarray((vec![1.0f64, f64::NAN, f64::NAN, f64::NAN, -0.0], &dg));
    let out: Tensor<f64, _, _> = rt::atan2(&x, &y);
    assert_ulp_f64(&host(&out), &[f64::NAN; 5], 2, "atan2 f64 NaN class");

    // atan2 scalar roles and mixed promotion.
    let out: Tensor<f64, _, _> = rt::atan2(&rt::asarray((vec![0.0f64, -0.0], &dg)), -1i32);
    assert_ulp_f64(&host(&out), &[std::f64::consts::PI, -std::f64::consts::PI], 2, "atan2 f64 tensor / i32 scalar");
    let out: Tensor<f64, _, _> = rt::atan2(-0.0f64, &rt::asarray((vec![1.0f32, -1.0], &dg)));
    assert_ulp_f64(&host(&out), &[-0.0, -std::f64::consts::PI], 2, "atan2 f64 scalar / f32 tensor");
    let out: Tensor<f64, _, _> = rt::atan2(&rt::asarray((vec![false], &dg)), &rt::asarray((vec![-1i16], &dg)));
    assert_ulp_f64(&host(&out), &[std::f64::consts::PI], 2, "atan2 bool/i16 special");
    let out: Tensor<f64, _, _> = rt::atan2(&rt::asarray((vec![1.0f32, -1.0], &dg)), &rt::asarray((vec![2i32, 3], &dg)));
    assert_ulp_f64(
        &host(&out),
        &host(&rt::atan2(&rt::asarray((vec![1.0f32, -1.0], &dc)), &rt::asarray((vec![2i32, 3], &dc)))),
        2,
        "atan2 f32/i32 mixed",
    );

    // hypot: signed zeros, infinity domination, NaN class, exact triples.
    let x = rt::asarray((vec![0.0f32, -0.0, 0.0, -0.0], &dg));
    let y = rt::asarray((vec![0.0f32, 0.0, -0.0, -0.0], &dg));
    let out: Tensor<f32, _, _> = rt::hypot(&x, &y);
    assert_ulp_f32(&host(&out), &[0.0, 0.0, 0.0, 0.0], 2, "hypot f32 signed zeros");
    let x = rt::asarray((vec![0.0f32, -0.0, 1.0, -1.0], &dg));
    let y = rt::asarray((vec![1.0f32, 1.0, 0.0, -0.0], &dg));
    let out: Tensor<f32, _, _> = rt::hypot(&x, &y);
    assert_ulp_f32(&host(&out), &[1.0, 1.0, 1.0, 1.0], 2, "hypot f32 zero/nonzero");
    let x = rt::asarray((
        vec![
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::NAN,
        ],
        &dg,
    ));
    let y = rt::asarray((
        vec![
            0.0f32,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
        &dg,
    ));
    let out: Tensor<f32, _, _> = rt::hypot(&x, &y);
    assert_ulp_f32(&host(&out), &[f32::INFINITY; 10], 2, "hypot f32 infinity domination");
    let x = rt::asarray((vec![f32::NAN, 1.0, 0.0, -0.0], &dg));
    let y = rt::asarray((vec![1.0f32, f32::NAN, f32::NAN, f32::NAN], &dg));
    let out: Tensor<f32, _, _> = rt::hypot(&x, &y);
    assert_ulp_f32(&host(&out), &[f32::NAN; 4], 2, "hypot f32 NaN class");
    let x = rt::asarray((vec![3.0f32, -3.0, 5.0, 8.0], &dg));
    let y = rt::asarray((vec![4.0f32, 4.0, 12.0, -15.0], &dg));
    let out: Tensor<f32, _, _> = rt::hypot(&x, &y);
    assert_ulp_f32(&host(&out), &[5.0, 5.0, 13.0, 17.0], 2, "hypot f32 Pythagorean");
    let out: Tensor<f32, _, _> = rt::hypot(&rt::asarray((vec![-0.0f32, 0.0], &dg)), -0.0f32);
    assert_ulp_f32(&host(&out), &[0.0, 0.0], 2, "hypot f32 tensor / scalar zeros");
    let out: Tensor<f32, _, _> = rt::hypot(f32::NEG_INFINITY, &rt::asarray((vec![1.0f32, f32::NAN], &dg)));
    assert_ulp_f32(&host(&out), &[f32::INFINITY, f32::INFINITY], 2, "hypot f32 scalar inf / tensor");
    let out: Tensor<f32, _, _> = rt::hypot(f32::NAN, &rt::asarray((vec![f32::INFINITY, 1.0], &dg)));
    assert_ulp_f32(&host(&out), &[f32::INFINITY, f32::NAN], 2, "hypot f32 scalar NaN / tensor");
    let out: Tensor<f32, _, _> =
        rt::hypot(&rt::asarray((vec![false, true], &dg)), &rt::asarray((vec![f32::INFINITY, 0.0], &dg)));
    assert_ulp_f32(&host(&out), &[f32::INFINITY, 1.0], 2, "hypot bool/f32 mixed");
    let out: Tensor<f32, _, _> =
        rt::hypot(&rt::asarray((vec![0i16, -3], &dg)), &rt::asarray((vec![f32::INFINITY, 4.0], &dg)));
    assert_ulp_f32(&host(&out), &[f32::INFINITY, 5.0], 2, "hypot i16/f32 mixed");

    let x = rt::asarray((vec![0.0f64, -0.0, 0.0, -0.0], &dg));
    let y = rt::asarray((vec![0.0f64, 0.0, -0.0, -0.0], &dg));
    let out: Tensor<f64, _, _> = rt::hypot(&x, &y);
    assert_ulp_f64(&host(&out), &[0.0, 0.0, 0.0, 0.0], 4, "hypot f64 signed zeros");
    let x = rt::asarray((vec![3.0f64, -3.0, 5.0, 8.0], &dg));
    let y = rt::asarray((vec![4.0f64, 4.0, 12.0, -15.0], &dg));
    let out: Tensor<f64, _, _> = rt::hypot(&x, &y);
    assert_ulp_f64(&host(&out), &[5.0, 5.0, 13.0, 17.0], 4, "hypot f64 Pythagorean");
    let x = rt::asarray((
        vec![
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::NAN,
        ],
        &dg,
    ));
    let y = rt::asarray((
        vec![
            0.0f64,
            1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
        &dg,
    ));
    let out: Tensor<f64, _, _> = rt::hypot(&x, &y);
    assert_ulp_f64(&host(&out), &[f64::INFINITY; 10], 4, "hypot f64 infinity domination");
    let x = rt::asarray((vec![f64::NAN, 1.0, 0.0, -0.0], &dg));
    let y = rt::asarray((vec![1.0f64, f64::NAN, f64::NAN, f64::NAN], &dg));
    let out: Tensor<f64, _, _> = rt::hypot(&x, &y);
    assert_ulp_f64(&host(&out), &[f64::NAN; 4], 4, "hypot f64 NaN class");
    let out: Tensor<f64, _, _> = rt::hypot(&rt::asarray((vec![-0.0f64, 0.0], &dg)), -0.0f64);
    assert_ulp_f64(&host(&out), &[0.0, 0.0], 4, "hypot f64 tensor / scalar zeros");
    let out: Tensor<f64, _, _> = rt::hypot(f64::NEG_INFINITY, &rt::asarray((vec![1.0f64, f64::NAN], &dg)));
    assert_ulp_f64(&host(&out), &[f64::INFINITY, f64::INFINITY], 4, "hypot f64 scalar inf / tensor");
    let out: Tensor<f64, _, _> = rt::hypot(f64::NAN, &rt::asarray((vec![f64::INFINITY, 1.0], &dg)));
    assert_ulp_f64(&host(&out), &[f64::INFINITY, f64::NAN], 4, "hypot f64 scalar NaN / tensor");
}

fn special_grid_f32() -> (Vec<f32>, Vec<f32>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let triples = [
        (1.0f32, 1.0f32),
        (-1.0, 1.0),
        (1.0, -1.0),
        (-1.0, -1.0),
        (3.0, 4.0),
        (-3.0, 4.0),
        (5.0, 12.0),
        (-5.0, 12.0),
        (4.0, 3.0),
        (-4.0, 3.0),
        (1.0, 7.0),
        (7.0, 1.0),
    ];
    for &e in &[-120i32, -40, 0, 40, 120] {
        let m = 2.0f32.powi(e);
        for &(a, b) in &triples {
            xs.push(a * m);
            ys.push(b * m);
        }
    }
    for &(a, b) in &[
        (1.0f32, 1e-10f32),
        (-1.0, 1e-10),
        (1e10, -1.0),
        (1.0, 1e10),
        (1e-10, 1e10),
        (3.0, 7.0),
        (-3.7, 8.1),
        (12.5, -0.3),
        (0.0, -1.0),
        (-0.0, 1.0),
    ] {
        xs.push(a);
        ys.push(b);
    }
    let mut s: u32 = 0x1234_5678;
    for _ in 0..32 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let a = ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let b = ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        xs.push(a * 3.0);
        ys.push(b * 3.0);
    }
    (xs, ys)
}

fn special_grid_f64() -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let triples = [
        (1.0f64, 1.0f64),
        (-1.0, 1.0),
        (1.0, -1.0),
        (-1.0, -1.0),
        (3.0, 4.0),
        (-3.0, 4.0),
        (5.0, 12.0),
        (-5.0, 12.0),
        (4.0, 3.0),
        (-4.0, 3.0),
        (1.0, 7.0),
        (7.0, 1.0),
    ];
    for &e in &[-900i32, -300, 0, 300, 900] {
        let m = 2.0f64.powi(e);
        for &(a, b) in &triples {
            xs.push(a * m);
            ys.push(b * m);
        }
    }
    for &(a, b) in &[
        (1.0f64, 1e-200f64),
        (-1.0, 1e-200),
        (1e200, -1.0),
        (1.0, 1e200),
        (1e-200, 1e200),
        (3.0, 7.0),
        (-3.7, 8.1),
        (12.5, -0.3),
        (0.0, -1.0),
        (-0.0, 1.0),
    ] {
        xs.push(a);
        ys.push(b);
    }
    let mut s: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..32 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let a = ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let b = ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        xs.push(a * 3.0);
        ys.push(b * 3.0);
    }
    (xs, ys)
}

#[test]
fn new_ops_special_ulp_and_hypot_boundary() {
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // Compact deterministic finite grids: scaling triples, mixed magnitudes,
    // and a fixed-seed LCG. ±MAX operands are excluded from the parity grids.
    let (xs, ys) = special_grid_f32();
    let xg = rt::asarray((xs.clone(), &dg));
    let yg = rt::asarray((ys.clone(), &dg));
    let xc = rt::asarray((xs, &dc));
    let yc = rt::asarray((ys, &dc));
    let atan_g = host(&rt::atan2(&xg, &yg));
    let atan_c = host(&rt::atan2(&xc, &yc));
    let mut max_ulp = 0u32;
    for (a, c) in atan_g.iter().zip(&atan_c) {
        assert!(a.is_finite() && c.is_finite(), "atan2 f32 grid produced non-finite {a} / {c}");
        max_ulp = max_ulp.max(ulp_f32_distance(*a, *c));
    }
    assert!(max_ulp <= 4, "atan2 f32 grid max ULP {max_ulp} > 4");
    let hypot_g = host(&rt::hypot(&xg, &yg));
    let hypot_c = host(&rt::hypot(&xc, &yc));
    let mut max_ulp = 0u32;
    for (a, c) in hypot_g.iter().zip(&hypot_c) {
        assert!(a.is_finite() && c.is_finite(), "hypot f32 grid produced non-finite {a} / {c}");
        max_ulp = max_ulp.max(ulp_f32_distance(*a, *c));
    }
    assert!(max_ulp <= 2, "hypot f32 grid max ULP {max_ulp} > 2");

    let (xs, ys) = special_grid_f64();
    let xg = rt::asarray((xs.clone(), &dg));
    let yg = rt::asarray((ys.clone(), &dg));
    let xc = rt::asarray((xs, &dc));
    let yc = rt::asarray((ys, &dc));
    let atan_g = host(&rt::atan2(&xg, &yg));
    let atan_c = host(&rt::atan2(&xc, &yc));
    let mut max_ulp = 0u64;
    for (a, c) in atan_g.iter().zip(&atan_c) {
        assert!(a.is_finite() && c.is_finite(), "atan2 f64 grid produced non-finite {a} / {c}");
        max_ulp = max_ulp.max(ulp_f64_distance(*a, *c));
    }
    assert!(max_ulp <= 2, "atan2 f64 grid max ULP {max_ulp} > 2");
    let hypot_g = host(&rt::hypot(&xg, &yg));
    let hypot_c = host(&rt::hypot(&xc, &yc));
    let mut max_ulp = 0u64;
    for (a, c) in hypot_g.iter().zip(&hypot_c) {
        assert!(a.is_finite() && c.is_finite(), "hypot f64 grid produced non-finite {a} / {c}");
        max_ulp = max_ulp.max(ulp_f64_distance(*a, *c));
    }
    assert!(max_ulp <= 4, "hypot f64 grid max ULP {max_ulp} > 4");

    // Pinned f64 overflow boundary: with small finite nonzero partners (±1, ±2),
    // CUDA libdevice hypot overflows for ±MAX; CPU/HIP return f64::MAX.
    let boundary_expected = if cfg!(rstsr_hip) { f64::MAX } else { f64::INFINITY };
    for (index, (x, y)) in
        [(f64::MAX, 1.0), (-f64::MAX, 1.0), (f64::MAX, 2.0), (f64::MAX, -1.0), (-f64::MAX, 2.0)].into_iter().enumerate()
    {
        let xg = rt::asarray((vec![x], &dg));
        let yg = rt::asarray((vec![y], &dg));
        let got = host(&rt::hypot(&xg, &yg));
        assert_eq!(got, vec![boundary_expected], "hypot f64 overflow boundary case {index}");
        let xc = rt::asarray((vec![x], &dc));
        let yc = rt::asarray((vec![y], &dc));
        let cpu = host(&rt::hypot(&xc, &yc));
        assert_eq!(cpu, vec![f64::MAX], "CPU hypot f64 boundary baseline case {index}");
    }
    let max_tensor = rt::asarray((vec![f64::MAX], &dg));
    let max_tensor_c = rt::asarray((vec![f64::MAX], &dc));
    assert_eq!(host(&rt::hypot(&max_tensor, 1.0f64)), vec![boundary_expected], "hypot f64 scalar-rhs boundary");
    assert_eq!(host(&rt::hypot(1.0f64, &max_tensor)), vec![boundary_expected], "hypot f64 scalar-lhs boundary");
    let one = rt::asarray((vec![1.0f64], &dc));
    assert_eq!(host(&rt::hypot(&max_tensor_c, &one)), vec![f64::MAX], "CPU hypot f64 scalar-rhs baseline");
    assert_eq!(host(&rt::hypot(&one, &max_tensor_c)), vec![f64::MAX], "CPU hypot f64 scalar-lhs baseline");

    // Backend-independent boundary controls.
    for (x, y, expected) in [
        (f64::MAX, 0.0, f64::MAX),
        (-f64::MAX, 0.0, f64::MAX),
        (f64::MAX, f64::MAX, f64::INFINITY),
        (-f64::MAX, -f64::MAX, f64::INFINITY),
    ] {
        let got = host(&rt::hypot(&rt::asarray((vec![x], &dg)), &rt::asarray((vec![y], &dg))));
        assert_eq!(got, vec![expected], "hypot f64 boundary control ({x}, {y})");
    }
}

#[test]
fn new_ops_special_layout_orders() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let mut dg = DeviceCuda::new(0);
        let mut dc = DeviceCpuSerial::default();
        dg.set_default_order(order);
        dc.set_default_order(order);

        macro_rules! check_layout {
            ($a:expr, $b:expr, $ac:expr, $bc:expr, $name:expr, $expect_contig:expr) => {{
                let tag = format!("{:?} {}", order, $name);
                let atan: Tensor<f64, _, _> = rt::atan2($a, $b);
                let atan_c: Tensor<f64, _, _> = rt::atan2($ac, $bc);
                assert!(atan.layout() == atan_c.layout(), "{tag} atan2 layout");
                if let Some((c, f)) = $expect_contig {
                    assert_eq!(atan.layout().c_contig(), c, "{tag} atan2 c_contig");
                    assert_eq!(atan.layout().f_contig(), f, "{tag} atan2 f_contig");
                }
                assert_ulp_f64(&host_flat!(atan), &host_flat!(atan_c), 2, &format!("{tag} atan2"));

                let hypot: Tensor<f64, _, _> = rt::hypot($a, $b);
                let hypot_c: Tensor<f64, _, _> = rt::hypot($ac, $bc);
                assert!(hypot.layout() == hypot_c.layout(), "{tag} hypot layout");
                if let Some((c, f)) = $expect_contig {
                    assert_eq!(hypot.layout().c_contig(), c, "{tag} hypot c_contig");
                    assert_eq!(hypot.layout().f_contig(), f, "{tag} hypot f_contig");
                }
                assert_ulp_f64(&host_flat!(hypot), &host_flat!(hypot_c), 4, &format!("{tag} hypot"));

                let copy: Tensor<f64, _, _> = rt::copysign($a, $b);
                let copy_c: Tensor<f64, _, _> = rt::copysign($ac, $bc);
                assert!(copy.layout() == copy_c.layout(), "{tag} copysign layout");
                if let Some((c, f)) = $expect_contig {
                    assert_eq!(copy.layout().c_contig(), c, "{tag} copysign c_contig");
                    assert_eq!(copy.layout().f_contig(), f, "{tag} copysign f_contig");
                }
                assert_f64_bits(&host_flat!(copy), &host_flat!(copy_c), &format!("{tag} copysign"));

                let next: Tensor<f64, _, _> = rt::nextafter($a, $b);
                let next_c: Tensor<f64, _, _> = rt::nextafter($ac, $bc);
                assert!(next.layout() == next_c.layout(), "{tag} nextafter layout");
                if let Some((c, f)) = $expect_contig {
                    assert_eq!(next.layout().c_contig(), c, "{tag} nextafter c_contig");
                    assert_eq!(next.layout().f_contig(), f, "{tag} nextafter f_contig");
                }
                assert_f64_bits(&host_flat!(next), &host_flat!(next_c), &format!("{tag} nextafter"));

                // Scalar forms follow the input layout as well.
                let scalar_rhs: Tensor<f64, _, _> = rt::hypot($a, 2.5f32);
                let scalar_rhs_c: Tensor<f64, _, _> = rt::hypot($ac, 2.5f32);
                assert!(scalar_rhs.layout() == scalar_rhs_c.layout(), "{tag} scalar-rhs layout");
                if let Some((c, f)) = $expect_contig {
                    assert_eq!(scalar_rhs.layout().c_contig(), c, "{tag} scalar-rhs c_contig");
                    assert_eq!(scalar_rhs.layout().f_contig(), f, "{tag} scalar-rhs f_contig");
                }
                assert_ulp_f64(&host_flat!(scalar_rhs), &host_flat!(scalar_rhs_c), 4, &format!("{tag} scalar-rhs"));
                let scalar_lhs: Tensor<f64, _, _> = rt::atan2(2.5f32, $a);
                let scalar_lhs_c: Tensor<f64, _, _> = rt::atan2(2.5f32, $ac);
                assert!(scalar_lhs.layout() == scalar_lhs_c.layout(), "{tag} scalar-lhs layout");
                if let Some((c, f)) = $expect_contig {
                    assert_eq!(scalar_lhs.layout().c_contig(), c, "{tag} scalar-lhs c_contig");
                    assert_eq!(scalar_lhs.layout().f_contig(), f, "{tag} scalar-lhs f_contig");
                }
                assert_ulp_f64(&host_flat!(scalar_lhs), &host_flat!(scalar_lhs_c), 2, &format!("{tag} scalar-lhs"));
            }};
        }

        let av: Vec<i64> = (0..24).map(|i| i as i64 - 12).collect();
        let bv: Vec<f32> = (0..24).map(|i| (i % 5) as f32 + 1.0).collect();

        // C-contiguous inputs in both device default orders.
        let a = rt::asarray((av.clone(), &dg)).into_shape_with_args([4, 6], RowMajor);
        let b = rt::asarray((bv.clone(), &dg)).into_shape_with_args([4, 6], RowMajor);
        let ac = rt::asarray((av.clone(), &dc)).into_shape_with_args([4, 6], RowMajor);
        let bc = rt::asarray((bv.clone(), &dc)).into_shape_with_args([4, 6], RowMajor);
        check_layout!(&a, &b, &ac, &bc, "c_contig", Some((true, false)));

        // F-contiguous inputs: output follows F order under both devices.
        let a = rt::asarray((av.clone(), &dg)).into_shape_with_args([4, 6], ColMajor);
        let b = rt::asarray((bv.clone(), &dg)).into_shape_with_args([4, 6], ColMajor);
        let ac = rt::asarray((av.clone(), &dc)).into_shape_with_args([4, 6], ColMajor);
        let bc = rt::asarray((bv.clone(), &dc)).into_shape_with_args([4, 6], ColMajor);
        check_layout!(&a, &b, &ac, &bc, "f_contig", Some((false, true)));

        // Transposed and flipped views.
        let a = rt::asarray((av.clone(), &dg)).into_shape_with_args([4, 6], RowMajor).into_permute_dims((1, 0));
        let b = rt::asarray((bv.clone(), &dg)).into_shape_with_args([4, 6], RowMajor).into_permute_dims((1, 0));
        let ac = rt::asarray((av.clone(), &dc)).into_shape_with_args([4, 6], RowMajor).into_permute_dims((1, 0));
        let bc = rt::asarray((bv.clone(), &dc)).into_shape_with_args([4, 6], RowMajor).into_permute_dims((1, 0));
        check_layout!(&a, &b, &ac, &bc, "transpose", None);
        let a = rt::flip(&a, 1);
        let b = rt::flip(&b, 0);
        let ac = rt::flip(&ac, 1);
        let bc = rt::flip(&bc, 0);
        check_layout!(&a, &b, &ac, &bc, "flip", None);

        // Broadcast: [4, 6] against [1, 6].
        let a = rt::asarray((av.clone(), &dg)).into_shape_with_args([4, 6], RowMajor);
        let b = rt::asarray((vec![1.5f32, -2.5, 3.5, 0.5, -1.5, 2.5], &dg)).into_shape_with_args([1, 6], RowMajor);
        let ac = rt::asarray((av.clone(), &dc)).into_shape_with_args([4, 6], RowMajor);
        let bc = rt::asarray((vec![1.5f32, -2.5, 3.5, 0.5, -1.5, 2.5], &dc)).into_shape_with_args([1, 6], RowMajor);
        check_layout!(&a, &b, &ac, &bc, "broadcast", None);

        // Empty tensors: no addressable elements; contiguous in both orders.
        let a: Tensor<i64, _, _> = rt::zeros(([0, 3], &dg));
        let b: Tensor<f32, _, _> = rt::zeros(([0, 3], &dg));
        let ac: Tensor<i64, _, _> = rt::zeros(([0, 3], &dc));
        let bc: Tensor<f32, _, _> = rt::zeros(([0, 3], &dc));
        check_layout!(&a, &b, &ac, &bc, "empty", Some((true, true)));

        // Mixed input layouts: fallback to the device default order.
        let a = rt::asarray((av.clone(), &dg)).into_shape_with_args([4, 6], RowMajor);
        let b = rt::asarray((bv.clone(), &dg)).into_shape_with_args([4, 6], ColMajor);
        let ac = rt::asarray((av.clone(), &dc)).into_shape_with_args([4, 6], RowMajor);
        let bc = rt::asarray((bv.clone(), &dc)).into_shape_with_args([4, 6], ColMajor);
        let out: Tensor<f64, _, _> = rt::atan2(&a, &b);
        let out_c: Tensor<f64, _, _> = rt::atan2(&ac, &bc);
        assert!(out.layout() == out_c.layout(), "{order:?} mixed layout equality");
        match order {
            RowMajor => assert!(out.layout().c_contig(), "mixed C/F under RowMajor must be c_contig"),
            ColMajor => assert!(out.layout().f_contig(), "mixed C/F under ColMajor must be f_contig"),
        }
        assert_ulp_f64(&host_flat!(out), &host_flat!(out_c), 2, "mixed layout values");
    }
}

// ---------------------------------------------------------------------------
// Complex `sign` matches CPU `ExtNum::ext_sign`: componentwise z / |z| and zero
// magnitude -> +0 (no NumPy special infinity branches). Rows avoid top-binade
// hypot-dependent inputs, so the expectations are independent of the hypot
// algorithm.
// ---------------------------------------------------------------------------

#[test]
fn regression_csign_componentwise_and_zero() {
    require_device!();
    use num::Complex;
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    let check64 = |tag: &str, rows: &[Complex<f64>], want: &[Complex<f64>]| {
        let zg = rt::asarray((rows.to_vec(), &dg));
        let zc = rt::asarray((rows.to_vec(), &dc));
        let got = host(&rt::sign(&zg));
        let cpu = host(&rt::sign(&zc));
        assert_eq!(got.len(), want.len(), "{tag}: length");
        for (i, w) in want.iter().enumerate() {
            for (who, v) in [("gpu", got[i]), ("cpu", cpu[i])] {
                for (comp, gv, wv) in [("re", v.re, w.re), ("im", v.im, w.im)] {
                    if wv.is_nan() {
                        assert!(gv.is_nan(), "{tag}[{i}] {who}.{comp}: got {gv}, want NaN");
                    } else {
                        assert_eq!(gv.to_bits(), wv.to_bits(), "{tag}[{i}] {who}.{comp}: got {gv} vs {wv}");
                    }
                }
            }
        }
    };
    let z64 = |re: f64, im: f64| Complex::new(re, im);
    let rows64 = [
        z64(3.0, 4.0),
        z64(-3.0, -4.0),
        z64(0.0, -5.0),
        z64(-0.0, 5.0),
        z64(0.0, 0.0),
        z64(-0.0, -0.0),
        z64(-0.0, 0.0),
        z64(0.0, -0.0),
        z64(f64::MAX, 0.0),
        z64(-f64::MAX, 0.0),
        z64(0.0, f64::MAX),
        z64(f64::NAN, 1.0),
        z64(1.0, f64::NAN),
        z64(f64::INFINITY, 1.0),
        z64(f64::INFINITY, -1.0),
        z64(-f64::INFINITY, 1.0),
        z64(1.0, f64::INFINITY),
        z64(-1.0, f64::INFINITY),
        z64(f64::INFINITY, f64::INFINITY),
    ];
    let want64 = [
        z64(0.6, 0.8),
        z64(-0.6, -0.8),
        z64(0.0, -1.0),
        z64(-0.0, 1.0),
        z64(0.0, 0.0),
        z64(0.0, 0.0),
        z64(0.0, 0.0),
        z64(0.0, 0.0),
        z64(1.0, 0.0),
        z64(-1.0, 0.0),
        z64(0.0, 1.0),
        z64(f64::NAN, f64::NAN),
        z64(f64::NAN, f64::NAN),
        z64(f64::NAN, 0.0),
        z64(f64::NAN, -0.0),
        z64(f64::NAN, 0.0),
        z64(0.0, f64::NAN),
        z64(-0.0, f64::NAN),
        z64(f64::NAN, f64::NAN),
    ];
    check64("csign c64", &rows64, &want64);

    let check32 = |tag: &str, rows: &[Complex<f32>], want: &[Complex<f32>]| {
        let zg = rt::asarray((rows.to_vec(), &dg));
        let zc = rt::asarray((rows.to_vec(), &dc));
        let got = host(&rt::sign(&zg));
        let cpu = host(&rt::sign(&zc));
        assert_eq!(got.len(), want.len(), "{tag}: length");
        for (i, w) in want.iter().enumerate() {
            for (who, v) in [("gpu", got[i]), ("cpu", cpu[i])] {
                for (comp, gv, wv) in [("re", v.re, w.re), ("im", v.im, w.im)] {
                    if wv.is_nan() {
                        assert!(gv.is_nan(), "{tag}[{i}] {who}.{comp}: got {gv}, want NaN");
                    } else {
                        assert_eq!(gv.to_bits(), wv.to_bits(), "{tag}[{i}] {who}.{comp}: got {gv} vs {wv}");
                    }
                }
            }
        }
    };
    let z32 = |re: f32, im: f32| Complex::new(re, im);
    let rows32 = [
        z32(3.0, 4.0),
        z32(-3.0, -4.0),
        z32(0.0, -5.0),
        z32(-0.0, 5.0),
        z32(0.0, 0.0),
        z32(-0.0, -0.0),
        z32(-0.0, 0.0),
        z32(0.0, -0.0),
        z32(f32::MAX, 0.0),
        z32(-f32::MAX, 0.0),
        z32(0.0, f32::MAX),
        z32(f32::NAN, 1.0),
        z32(1.0, f32::NAN),
        z32(f32::INFINITY, 1.0),
        z32(f32::INFINITY, -1.0),
        z32(-f32::INFINITY, 1.0),
        z32(1.0, f32::INFINITY),
        z32(-1.0, f32::INFINITY),
        z32(f32::INFINITY, f32::INFINITY),
    ];
    let want32 = [
        z32(0.6, 0.8),
        z32(-0.6, -0.8),
        z32(0.0, -1.0),
        z32(-0.0, 1.0),
        z32(0.0, 0.0),
        z32(0.0, 0.0),
        z32(0.0, 0.0),
        z32(0.0, 0.0),
        z32(1.0, 0.0),
        z32(-1.0, 0.0),
        z32(0.0, 1.0),
        z32(f32::NAN, f32::NAN),
        z32(f32::NAN, f32::NAN),
        z32(f32::NAN, 0.0),
        z32(f32::NAN, -0.0),
        z32(f32::NAN, 0.0),
        z32(0.0, f32::NAN),
        z32(-0.0, f32::NAN),
        z32(f32::NAN, f32::NAN),
    ];
    check32("csign c32", &rows32, &want32);
}

// ---------------------------------------------------------------------------
// Runtime dtype guards for the OpRem family
// ---------------------------------------------------------------------------

/// Direct `OpRemAPI::op_mutc_refa_refb` on a pre-filled output canary.
fn rem_canary<TA, TB, TC>(device: &DeviceCuda, a: &[TA], b: &[TB], canary: &[TC]) -> (Result<()>, Vec<TC>)
where
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    TC: CudaDType + CudaArith,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + DeviceToCpuAPI<TC>
        + OpRemAPI<TA, TB, TC, IxD>,
{
    let a: Tensor<TA, DeviceCuda, IxD> = rt::asarray((a.to_vec(), device));
    let b: Tensor<TB, DeviceCuda, IxD> = rt::asarray((b.to_vec(), device));
    let c: Tensor<TC, DeviceCuda, IxD> = rt::asarray((canary.to_vec(), device));
    let (mut c_raw, lc) = c.into_raw_parts();
    // SAFETY: on success the op writes every element; on error nothing is written. The
    // pre-filled canary bytes are valid `MaybeUninit` storage either way.
    let res = unsafe {
        let c_uninit = c_raw.raw_mut() as *mut CudaBuffer<TC> as *mut CudaBuffer<MaybeUninit<TC>>;
        OpRemAPI::<TA, TB, TC, IxD>::op_mutc_refa_refb(
            device,
            &mut *c_uninit,
            &lc,
            a.raw(),
            a.layout(),
            b.raw(),
            b.layout(),
        )
    };
    let after = DeviceToCpuAPI::<TC>::to_cpu_vec(Tensor::new(c_raw, lc).storage()).rstsr_unwrap();
    (res, after)
}

fn rem_scalar_rhs_canary<TA, TB, TC>(device: &DeviceCuda, a: &[TA], b: TB, canary: &[TC]) -> (Result<()>, Vec<TC>)
where
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    TC: CudaDType + CudaArith,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TC>
        + DeviceToCpuAPI<TC>
        + OpRemAPI<TA, TB, TC, IxD>,
{
    let a: Tensor<TA, DeviceCuda, IxD> = rt::asarray((a.to_vec(), device));
    let c: Tensor<TC, DeviceCuda, IxD> = rt::asarray((canary.to_vec(), device));
    let (mut c_raw, lc) = c.into_raw_parts();
    // SAFETY: as in `rem_canary`; every written element is initialized or none is.
    let res = unsafe {
        let c_uninit = c_raw.raw_mut() as *mut CudaBuffer<TC> as *mut CudaBuffer<MaybeUninit<TC>>;
        OpRemAPI::<TA, TB, TC, IxD>::op_mutc_refa_numb(device, &mut *c_uninit, &lc, a.raw(), a.layout(), b)
    };
    let after = DeviceToCpuAPI::<TC>::to_cpu_vec(Tensor::new(c_raw, lc).storage()).rstsr_unwrap();
    (res, after)
}

fn rem_scalar_lhs_canary<TA, TB, TC>(device: &DeviceCuda, a: TA, b: &[TB], canary: &[TC]) -> (Result<()>, Vec<TC>)
where
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    TC: CudaDType + CudaArith,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + DeviceToCpuAPI<TC>
        + OpRemAPI<TA, TB, TC, IxD>,
{
    let b: Tensor<TB, DeviceCuda, IxD> = rt::asarray((b.to_vec(), device));
    let c: Tensor<TC, DeviceCuda, IxD> = rt::asarray((canary.to_vec(), device));
    let (mut c_raw, lc) = c.into_raw_parts();
    // SAFETY: as in `rem_canary`; every written element is initialized or none is.
    let res = unsafe {
        let c_uninit = c_raw.raw_mut() as *mut CudaBuffer<TC> as *mut CudaBuffer<MaybeUninit<TC>>;
        OpRemAPI::<TA, TB, TC, IxD>::op_mutc_numa_refb(device, &mut *c_uninit, &lc, a, b.raw(), b.layout())
    };
    let after = DeviceToCpuAPI::<TC>::to_cpu_vec(Tensor::new(c_raw, lc).storage()).rstsr_unwrap();
    (res, after)
}

macro_rules! rem_mut_helpers {
    ($refb:ident, $numb:ident, $Op:ident) => {
        fn $refb<TA, TB>(device: &DeviceCuda, dest: &[TA], src: &[TB]) -> (Result<()>, Vec<TA>)
        where
            TA: CudaDType + CudaArith,
            TB: CudaDType + CudaArith,
            DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
                + DeviceCreationAnyAPI<TA>
                + DeviceCreationAnyAPI<TB>
                + DeviceToCpuAPI<TA>
                + $Op<TA, TB, IxD>,
        {
            let a: Tensor<TA, DeviceCuda, IxD> = rt::asarray((dest.to_vec(), device));
            let b: Tensor<TB, DeviceCuda, IxD> = rt::asarray((src.to_vec(), device));
            let (mut a_raw, la) = a.into_raw_parts();
            let res = $Op::<TA, TB, IxD>::op_muta_refb(device, a_raw.raw_mut(), &la, b.raw(), b.layout());
            let after = DeviceToCpuAPI::<TA>::to_cpu_vec(Tensor::new(a_raw, la).storage()).rstsr_unwrap();
            (res, after)
        }

        fn $numb<TA, TB>(device: &DeviceCuda, dest: &[TA], b: TB) -> (Result<()>, Vec<TA>)
        where
            TA: CudaDType + CudaArith,
            TB: CudaDType + CudaArith,
            DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
                + DeviceCreationAnyAPI<TA>
                + DeviceToCpuAPI<TA>
                + $Op<TA, TB, IxD>,
        {
            let a: Tensor<TA, DeviceCuda, IxD> = rt::asarray((dest.to_vec(), device));
            let (mut a_raw, la) = a.into_raw_parts();
            let res = $Op::<TA, TB, IxD>::op_muta_numb(device, a_raw.raw_mut(), &la, b);
            let after = DeviceToCpuAPI::<TA>::to_cpu_vec(Tensor::new(a_raw, la).storage()).rstsr_unwrap();
            (res, after)
        }
    };
}

rem_mut_helpers!(rem_assign_canary, rem_assign_scalar_canary, OpRemAssignAPI);
rem_mut_helpers!(rem_lconsume_canary, rem_lconsume_scalar_canary, OpLConsumeRemAPI);

fn rem_rconsume_canary<TA, TB>(device: &DeviceCuda, src: &[TA], dest: &[TB]) -> (Result<()>, Vec<TB>)
where
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    DeviceCuda: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceToCpuAPI<TB>
        + OpRConsumeRemAPI<TA, TB, IxD>,
{
    let a: Tensor<TA, DeviceCuda, IxD> = rt::asarray((src.to_vec(), device));
    let b: Tensor<TB, DeviceCuda, IxD> = rt::asarray((dest.to_vec(), device));
    let (mut b_raw, lb) = b.into_raw_parts();
    let res = OpRConsumeRemAPI::<TA, TB, IxD>::op_muta_refb(device, b_raw.raw_mut(), &lb, a.raw(), a.layout());
    let after = DeviceToCpuAPI::<TB>::to_cpu_vec(Tensor::new(b_raw, lb).storage()).rstsr_unwrap();
    (res, after)
}

fn rem_rconsume_scalar_canary<TA, TB>(device: &DeviceCuda, a: TA, dest: &[TB]) -> (Result<()>, Vec<TB>)
where
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    DeviceCuda: DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceCreationAnyAPI<TB>
        + DeviceToCpuAPI<TB>
        + OpRConsumeRemAPI<TA, TB, IxD>,
{
    let b: Tensor<TB, DeviceCuda, IxD> = rt::asarray((dest.to_vec(), device));
    let (mut b_raw, lb) = b.into_raw_parts();
    let res = OpRConsumeRemAPI::<TA, TB, IxD>::op_muta_numb(device, b_raw.raw_mut(), &lb, a);
    let after = DeviceToCpuAPI::<TB>::to_cpu_vec(Tensor::new(b_raw, lb).storage()).rstsr_unwrap();
    (res, after)
}

/// Invalid rem routes are `InvalidValue` before any launch across all four families, with exact
/// messages and untouched output canaries; empty inputs still refuse.
#[test]
fn rem_dtype_guard_refuses_invalid_routes_and_preserves_outputs() {
    use num::Complex;
    require_device!();
    let dg = DeviceCuda::new(0);
    let c32 = Complex::new(1.0f32, 2.0);
    let c64 = Complex::new(3.0f64, -1.0);
    let canary32 = vec![11.5f32; 3];
    let canary64 = vec![9.25f64; 3];

    macro_rules! check_rem_err {
        ($tag:expr, $run:expr, $tx:expr, $ty:expr, $tc:expr, $reason:expr, $canary:expr) => {{
            let (res, after) = $run;
            let msg = match res.unwrap_err().inner {
                rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
                other => panic!("{}: expected InvalidValue, got {:?}", $tag, other),
            };
            assert!(
                msg.ends_with(&format!("rem: no kernel for {} % {} -> {} ({})", $tx, $ty, $tc, $reason)),
                "{}: {}",
                $tag,
                msg
            );
            assert_eq!(after, $canary, "{}: output untouched", $tag);
        }};
    }
    let c2r = "complex-to-real cast has no kernel";
    let mixed = "mixed integer/float operands have no kernel";

    // --- OpRemAPI tensor-tensor ---
    check_rem_err!(
        "c32 % c32 -> f32",
        rem_canary::<Complex<f32>, Complex<f32>, f32>(&dg, &[c32; 3], &[c32; 3], &canary32),
        "rstsr_c32",
        "rstsr_c32",
        "float",
        c2r,
        canary32
    );
    check_rem_err!(
        "f32 % c64 -> f64",
        rem_canary::<f32, Complex<f64>, f64>(&dg, &[1.0f32; 3], &[c64; 3], &canary64),
        "float",
        "rstsr_c64",
        "double",
        c2r,
        canary64
    );
    check_rem_err!(
        "c64 % f32 -> f64",
        rem_canary::<Complex<f64>, f32, f64>(&dg, &[c64; 3], &[1.0f32; 3], &canary64),
        "rstsr_c64",
        "float",
        "double",
        c2r,
        canary64
    );
    check_rem_err!(
        "f32 % i32 -> f32",
        rem_canary::<f32, i32, f32>(&dg, &[1.0f32; 3], &[2i32; 3], &canary32),
        "float",
        "int",
        "float",
        mixed,
        canary32
    );
    check_rem_err!(
        "i64 % f32 -> f64",
        rem_canary::<i64, f32, f64>(&dg, &[3i64; 3], &[2.0f32; 3], &canary64),
        "long long",
        "float",
        "double",
        mixed,
        canary64
    );
    let zero_c64 = vec![Complex::new(0.0, 0.0); 3];
    check_rem_err!(
        "f32 % i32 -> c64 (mixed int/float with complex output)",
        rem_canary::<f32, i32, Complex<f64>>(&dg, &[1.0f32; 3], &[2i32; 3], &zero_c64),
        "float",
        "int",
        "rstsr_c64",
        mixed,
        zero_c64
    );

    // invalid triple with empty output still errors (guard precedes the empty short-circuit)
    let msg = match rem_canary::<Complex<f32>, Complex<f32>, f32>(&dg, &[], &[], &[]).0.unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
        other => panic!("empty invalid rem: expected InvalidValue, got {other:?}"),
    };
    assert!(msg.contains("rstsr_c32 % rstsr_c32 -> float (complex-to-real cast has no kernel)"), "{msg}");

    // --- OpRemAPI scalar forms ---
    let (res, after) = rem_scalar_rhs_canary::<Complex<f32>, f32, f32>(&dg, &[c32; 3], 2.0f32, &canary32);
    let msg = match res.unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
        other => panic!("scalar rhs complex->real: expected InvalidValue, got {other:?}"),
    };
    assert!(
        msg.ends_with("rem: no kernel for rstsr_c32 % float -> float (complex-to-real cast has no kernel)"),
        "{msg}"
    );
    assert_eq!(after, canary32);
    let (res, after) = rem_scalar_rhs_canary::<f32, i32, f32>(&dg, &[1.0f32; 3], 2i32, &canary32);
    let msg = match res.unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
        other => panic!("scalar rhs mixed: expected InvalidValue, got {other:?}"),
    };
    assert!(
        msg.ends_with("rem: no kernel for float % int -> float (mixed integer/float operands have no kernel)"),
        "{msg}"
    );
    assert_eq!(after, canary32);
    let (res, after) = rem_scalar_lhs_canary::<f32, Complex<f64>, f64>(&dg, 2.0f32, &[c64; 3], &canary64);
    let msg = match res.unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
        other => panic!("scalar lhs complex->real: expected InvalidValue, got {other:?}"),
    };
    assert!(
        msg.ends_with("rem: no kernel for float % rstsr_c64 -> double (complex-to-real cast has no kernel)"),
        "{msg}"
    );
    assert_eq!(after, canary64);
    let (res, after) = rem_scalar_lhs_canary::<i32, f32, f32>(&dg, 3i32, &[1.0f32; 3], &canary32);
    let msg = match res.unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
        other => panic!("scalar lhs mixed: expected InvalidValue, got {other:?}"),
    };
    assert!(
        msg.ends_with("rem: no kernel for int % float -> float (mixed integer/float operands have no kernel)"),
        "{msg}"
    );
    assert_eq!(after, canary32);

    // --- assign, left-consume and right-consume families ---
    let check_err = |tag: &str, res: Result<()>, after: Vec<f32>, want_suffix: &str| {
        let msg = match res.unwrap_err().inner {
            rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
            other => panic!("{tag}: expected InvalidValue, got {other:?}"),
        };
        assert!(msg.ends_with(want_suffix), "{tag}: {msg}");
        assert_eq!(after, canary32, "{tag}: output untouched");
    };
    let mixed_suffix = "rem: no kernel for float % int -> float (mixed integer/float operands have no kernel)";
    let c2r_suffix = "rem: no kernel for float % rstsr_c32 -> float (complex-to-real cast has no kernel)";
    let (res, after) = rem_assign_canary::<f32, i32>(&dg, &canary32, &[2i32; 3]);
    check_err("assign mixed", res, after, mixed_suffix);
    let (res, after) = rem_assign_canary::<f32, Complex<f32>>(&dg, &canary32, &[c32; 3]);
    check_err("assign complex->real", res, after, c2r_suffix);
    let (res, after) = rem_assign_scalar_canary::<f32, i32>(&dg, &canary32, 2i32);
    check_err("assign scalar mixed", res, after, mixed_suffix);
    let (res, after) = rem_assign_scalar_canary::<f32, Complex<f32>>(&dg, &canary32, c32);
    check_err("assign scalar complex->real", res, after, c2r_suffix);
    let (res, after) = rem_lconsume_canary::<f32, i32>(&dg, &canary32, &[2i32; 3]);
    check_err("lconsume mixed", res, after, mixed_suffix);
    let (res, after) = rem_lconsume_canary::<f32, Complex<f32>>(&dg, &canary32, &[c32; 3]);
    check_err("lconsume complex->real", res, after, c2r_suffix);
    let (res, after) = rem_lconsume_scalar_canary::<f32, i32>(&dg, &canary32, 2i32);
    check_err("lconsume scalar mixed", res, after, mixed_suffix);
    let (res, after) = rem_lconsume_scalar_canary::<f32, Complex<f32>>(&dg, &canary32, c32);
    check_err("lconsume scalar complex->real", res, after, c2r_suffix);

    let check_r = |tag: &str, res: Result<()>, after: Vec<f32>, want_suffix: &str| {
        let msg = match res.unwrap_err().inner {
            rstsr_core::prelude_dev::RSTSRError::InvalidValue(m) => m,
            other => panic!("{tag}: expected InvalidValue, got {other:?}"),
        };
        assert!(msg.ends_with(want_suffix), "{tag}: {msg}");
        assert_eq!(after, canary32, "{tag}: divisor destination untouched");
    };
    let r_c2r = "rem: no kernel for rstsr_c32 % float -> float (complex-to-real cast has no kernel)";
    let r_mixed = "rem: no kernel for int % float -> float (mixed integer/float operands have no kernel)";
    let (res, after) = rem_rconsume_canary::<Complex<f32>, f32>(&dg, &[c32; 3], &canary32);
    check_r("rconsume complex->real", res, after, r_c2r);
    let (res, after) = rem_rconsume_canary::<i32, f32>(&dg, &[2i32; 3], &canary32);
    check_r("rconsume mixed", res, after, r_mixed);
    let (res, after) = rem_rconsume_scalar_canary::<Complex<f32>, f32>(&dg, c32, &canary32);
    check_r("rconsume scalar complex->real", res, after, r_c2r);
    let (res, after) = rem_rconsume_scalar_canary::<i32, f32>(&dg, 2i32, &canary32);
    check_r("rconsume scalar mixed", res, after, r_mixed);
}

/// Valid mixed routes: complex widths in both directions, real/int→complex, mixed real/int
/// widening, and the assign/consume families, all against host (or CPU) semantics.
#[test]
fn rem_mixed_and_complex_routes() {
    use num::Complex;
    require_device!();
    let dg = DeviceCuda::new(0);
    let dc = DeviceCpuSerial::default();

    // exact Gaussian-integer quotient/remainder rows (truncated quotient for both components)
    let a64 = [Complex::new(5.0, 2.0), Complex::new(-3.0, 1.0), Complex::new(7.0, -4.0)];
    let b64 = [Complex::new(2.0, 0.0), Complex::new(1.0, 1.0), Complex::new(3.0, 0.0)];
    let a32: Vec<Complex<f32>> = a64.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
    let b32: Vec<Complex<f32>> = b64.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
    let wide32 = |v: &[Complex<f32>]| -> Vec<Complex<f64>> {
        v.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect()
    };
    let narrow64 = |v: &[Complex<f64>]| -> Vec<Complex<f32>> {
        v.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect()
    };
    let rem_c64 = |a: &[Complex<f64>], b: &[Complex<f64>]| -> Vec<Complex<f64>> {
        a.iter().zip(b).map(|(&x, &y)| x % y).collect()
    };
    let rem_c32 = |a: &[Complex<f32>], b: &[Complex<f32>]| -> Vec<Complex<f32>> {
        a.iter().zip(b).map(|(&x, &y)| x % y).collect()
    };
    let zeros64 = vec![Complex::new(0.0, 0.0); 3];
    let zeros32 = vec![Complex::new(0.0f32, 0.0); 3];
    let run = |a: Vec<Complex<f64>>, b: Vec<Complex<f64>>| {
        let (res, after) = rem_canary::<Complex<f64>, Complex<f64>, Complex<f64>>(&dg, &a, &b, &zeros64);
        res.unwrap();
        after
    };

    // plain c64 and mixed widths (widening, output widening, divisor widening, narrowing)
    assert_eq!(run(a64.to_vec(), b64.to_vec()), rem_c64(&a64, &b64), "c64 % c64 -> c64");
    let (res, after) = rem_canary::<Complex<f32>, Complex<f64>, Complex<f64>>(&dg, &a32, &b64, &zeros64);
    res.unwrap();
    assert_eq!(after, rem_c64(&wide32(&a32), &b64), "c32 % c64 -> c64");
    let (res, after) = rem_canary::<Complex<f64>, Complex<f32>, Complex<f64>>(&dg, &a64, &b32, &zeros64);
    res.unwrap();
    assert_eq!(after, rem_c64(&a64, &wide32(&b32)), "c64 % c32 -> c64");
    let (res, after) = rem_canary::<Complex<f32>, Complex<f32>, Complex<f64>>(&dg, &a32, &b32, &zeros64);
    res.unwrap();
    assert_eq!(after, rem_c64(&wide32(&a32), &wide32(&b32)), "c32 % c32 -> c64");
    let (res, after) = rem_canary::<Complex<f64>, Complex<f64>, Complex<f32>>(&dg, &a64, &b64, &zeros32);
    res.unwrap();
    assert_eq!(after, rem_c32(&narrow64(&a64), &narrow64(&b64)), "c64 % c64 -> c32");

    // real/int -> complex and complex -> widened real/divisor
    let rf32 = [5.0f32, -7.0, 3.25];
    let rf64 = [5.0f64, -7.0, 3.25];
    let ri32 = [5i32, -7, 9];
    let b_real64 = [2.0f64, 2.0, 3.0];
    let b_real32 = [2.0f32, 2.0, 3.0];
    let (res, after) = rem_canary::<f32, Complex<f64>, Complex<f64>>(&dg, &rf32, &b64, &zeros64);
    res.unwrap();
    let wide_f32 = |v: &[f32]| -> Vec<Complex<f64>> { v.iter().map(|&x| Complex::new(x as f64, 0.0)).collect() };
    assert_eq!(after, rem_c64(&wide_f32(&rf32), &b64), "f32 % c64 -> c64");
    let (res, after) = rem_canary::<f64, Complex<f64>, Complex<f64>>(&dg, &rf64, &b64, &zeros64);
    res.unwrap();
    let wide_f64 = |v: &[f64]| -> Vec<Complex<f64>> { v.iter().map(|&x| Complex::new(x, 0.0)).collect() };
    assert_eq!(after, rem_c64(&wide_f64(&rf64), &b64), "f64 % c64 -> c64");
    let (res, after) = rem_canary::<i32, Complex<f64>, Complex<f64>>(&dg, &ri32, &b64, &zeros64);
    res.unwrap();
    let wide_i32 = |v: &[i32]| -> Vec<Complex<f64>> { v.iter().map(|&x| Complex::new(x as f64, 0.0)).collect() };
    assert_eq!(after, rem_c64(&wide_i32(&ri32), &b64), "i32 % c64 -> c64");
    let (res, after) = rem_canary::<Complex<f32>, f64, Complex<f64>>(&dg, &a32, &b_real64, &zeros64);
    res.unwrap();
    assert_eq!(after, rem_c64(&wide32(&a32), &wide_f64(&b_real64)), "c32 % f64 -> c64");
    let (res, after) = rem_canary::<i32, Complex<f32>, Complex<f32>>(&dg, &ri32, &b32, &zeros32);
    res.unwrap();
    let wide_i32_c32 = |v: &[i32]| -> Vec<Complex<f32>> { v.iter().map(|&x| Complex::new(x as f32, 0.0)).collect() };
    assert_eq!(after, rem_c32(&wide_i32_c32(&ri32), &b32), "i32 % c32 -> c32");
    let (res, after) = rem_canary::<Complex<f32>, f32, Complex<f32>>(&dg, &a32, &b_real32, &zeros32);
    res.unwrap();
    let wide_f32_c32 = |v: &[f32]| -> Vec<Complex<f32>> { v.iter().map(|&x| Complex::new(x, 0.0)).collect() };
    assert_eq!(after, rem_c32(&a32, &wide_f32_c32(&b_real32)), "c32 % f32 -> c32");

    // real mixed (f32 % f64 -> f64) against CPU floored remainder, and int mixed (i32 % i64 -> i64)
    let (res, after) = rem_canary::<f32, f64, f64>(&dg, &[-5.5f32, 5.5, 3.25], &[2.0f64, -2.0, 2.5], &[0.0; 3]);
    res.unwrap();
    let ac: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((vec![-5.5f64, 5.5, 3.25], &dc));
    let bc: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((vec![2.0f64, -2.0, 2.5], &dc));
    assert_eq!(after, host(&rt::rem(&ac, &bc)), "f32 % f64 -> f64");
    let (res, after) = rem_canary::<i32, i64, i64>(&dg, &[-7i32, 7, 9], &[3i64, 4, 5], &[0i64; 3]);
    res.unwrap();
    assert_eq!(after, vec![-1i64, 3, 4], "i32 % i64 -> i64");

    // OpRemAPI scalar forms: complex rhs and real scalar widened to complex
    let (res, after) = rem_scalar_rhs_canary::<Complex<f32>, Complex<f64>, Complex<f64>>(&dg, &a32, b64[2], &zeros64);
    res.unwrap();
    let want: Vec<Complex<f64>> = wide32(&a32).iter().map(|&x| x % b64[2]).collect();
    assert_eq!(after, want, "scalar rhs c32 % c64");
    let (res, after) = rem_scalar_lhs_canary::<Complex<f64>, f32, Complex<f64>>(&dg, a64[0], &b_real32, &zeros64);
    res.unwrap();
    let want: Vec<Complex<f64>> = b_real32.iter().map(|&x| a64[0] % Complex::new(x as f64, 0.0)).collect();
    assert_eq!(after, want, "scalar lhs c64 % f32");

    // assign (dest c64 %= src c32), assign scalar, left-consume (c64 %= int), right-consume
    let (res, after) = rem_assign_canary::<Complex<f64>, Complex<f32>>(&dg, &a64, &b32);
    res.unwrap();
    assert_eq!(after, rem_c64(&a64, &wide32(&b32)), "assign c64 %= c32");
    let (res, after) = rem_assign_scalar_canary::<Complex<f64>, Complex<f32>>(&dg, &a64, b32[2]);
    res.unwrap();
    let want: Vec<Complex<f64>> = a64.iter().map(|&x| x % wide32(&[b32[2]])[0]).collect();
    assert_eq!(after, want, "assign scalar c64 %= c32");
    let (res, after) = rem_lconsume_canary::<Complex<f64>, i32>(&dg, &a64, &[2i32, 3, 2]);
    res.unwrap();
    let want = rem_c64(&a64, &wide_i32(&[2i32, 3, 2]));
    assert_eq!(after, want, "left-consume c64 %= int");
    let (res, after) = rem_lconsume_scalar_canary::<Complex<f32>, i32>(&dg, &a32, 2i32);
    res.unwrap();
    let want = rem_c32(&a32, &wide_i32_c32(&[2i32; 3]));
    assert_eq!(after, want, "left-consume scalar c32 %= int");
    let (res, after) = rem_rconsume_canary::<f32, Complex<f64>>(&dg, &rf32, &b64);
    res.unwrap();
    assert_eq!(after, rem_c64(&wide_f32(&rf32), &b64), "right-consume f32 % c64");
    let (res, after) = rem_rconsume_canary::<Complex<f32>, Complex<f64>>(&dg, &a32, &b64);
    res.unwrap();
    assert_eq!(after, rem_c64(&wide32(&a32), &b64), "right-consume c32 % c64");
    let (res, after) = rem_rconsume_scalar_canary::<Complex<f32>, Complex<f64>>(&dg, a32[0], &b64);
    res.unwrap();
    let want: Vec<Complex<f64>> = b64.iter().map(|&y| wide32(&[a32[0]])[0] % y).collect();
    assert_eq!(after, want, "right-consume scalar c32 % c64");
}
