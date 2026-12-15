//! Integer reduction folds, wrapping arithmetic, split combines, and count predicates.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

macro_rules! integer_reduction_tests {
    ($name:ident, $split_name:ident, $t:ty, $min:expr, $max:expr, $low:expr, $unsigned:expr,
     $sum_wrap:expr, $prod_wrap:expr, $split_sum:expr) => {
        #[test]
        fn $name() {
            require_cuda!();
            let dev = DeviceCuda::new(0);
            let cpu = DeviceCpuSerial::default();
            let min = <$t>::MIN;
            let max = <$t>::MAX;

            let values: Vec<$t> = vec![1 as $t, 2, 3, 2, 1, 2];
            let a = rt::asarray((values.clone(), &dev)).into_shape([2, 3]);
            let c = rt::asarray((values, &cpu)).into_shape([2, 3]);
            assert_eq!(a.sum_all(), c.sum_all(), "normal sum_all");
            assert_eq!(a.prod_all(), c.prod_all(), "normal prod_all");
            assert_eq!(a.min_all(), c.min_all(), "normal min_all");
            assert_eq!(a.max_all(), c.max_all(), "normal max_all");
            assert_eq!(a.sum_axes(0).to_vec(), c.sum_axes(0).to_vec());
            assert_eq!(a.sum_axes(1).to_vec(), c.sum_axes(1).to_vec());
            assert_eq!(a.prod_axes(0).to_vec(), c.prod_axes(0).to_vec());
            assert_eq!(a.prod_axes(1).to_vec(), c.prod_axes(1).to_vec());
            assert_eq!(a.min_axes(0).to_vec(), c.min_axes(0).to_vec());
            assert_eq!(a.min_axes(1).to_vec(), c.min_axes(1).to_vec());
            assert_eq!(a.max_axes(0).to_vec(), c.max_axes(0).to_vec());
            assert_eq!(a.max_axes(1).to_vec(), c.max_axes(1).to_vec());

            let sentinel: Vec<$t> = vec![$min, $max, 1 as $t, 0 as $t];
            let s = rt::asarray((sentinel.clone(), &dev)).into_shape([2, 2]);
            let sc = rt::asarray((sentinel, &cpu)).into_shape([2, 2]);
            assert_eq!(s.min_all(), sc.min_all(), "sentinel min_all");
            assert_eq!(s.max_all(), sc.max_all(), "sentinel max_all");
            assert_eq!(s.min_axes(0).to_vec(), sc.min_axes(0).to_vec());
            assert_eq!(s.min_axes(1).to_vec(), sc.min_axes(1).to_vec());
            assert_eq!(s.max_axes(0).to_vec(), sc.max_axes(0).to_vec());
            assert_eq!(s.max_axes(1).to_vec(), sc.max_axes(1).to_vec());

            let positive = rt::asarray((vec![2 as $t, 3, 4], &dev));
            assert_eq!(positive.min_all(), 2 as $t);
            assert_eq!(positive.max_all(), 4 as $t);
            let low = rt::asarray(($low, &dev));
            assert_eq!(low.min_all(), if $unsigned { 0 as $t } else { (-4i64) as $t });
            assert_eq!(low.max_all(), if $unsigned { 2 as $t } else { (-1i64) as $t });

            let single = rt::asarray((vec![7 as $t], &dev));
            assert_eq!(single.sum_all(), 7 as $t, "single sum");
            assert_eq!(single.prod_all(), 7 as $t, "single prod");
            assert_eq!(single.min_all(), 7 as $t, "single min");
            assert_eq!(single.max_all(), 7 as $t, "single max");

            let wrap_sum = rt::asarray((vec![max, 1 as $t], &dev));
            assert_eq!(wrap_sum.sum_all(), $sum_wrap, "wrapping sum");
            let wrap_prod = rt::asarray((vec![max, 2 as $t], &dev));
            assert_eq!(wrap_prod.prod_all(), $prod_wrap, "wrapping prod");
            if !$unsigned {
                let signed = rt::asarray((vec![min, (-1i64) as $t], &dev));
                assert_eq!(signed.prod_all(), min, "MIN * -1 wraps to MIN");
            } else {
                let unsigned = rt::asarray((vec![max, max], &dev));
                assert_eq!(unsigned.prod_all(), 1 as $t, "MAX * MAX wraps to one");
            }

            let empty: Tensor<$t, _, _> = rt::zeros(([0, 3], &dev));
            assert_eq!(empty.sum_all(), 0 as $t);
            assert_eq!(empty.prod_all(), 1 as $t, "empty prod_all");
            assert_eq!(empty.sum_axes(0).to_vec(), vec![0 as $t; 3]);
            assert!(empty.sum_axes(1).to_vec().is_empty());
            assert!(rt::min_f(&empty).is_err());
            assert!(rt::max_f(&empty).is_err());
            assert!(rt::min_axes_f(&empty, 0).is_err());
            assert!(rt::max_axes_f(&empty, 1).is_err());

            let no_output: Tensor<$t, _, _> = rt::zeros(([2, 0], &dev));
            assert_eq!(no_output.sum_all(), 0 as $t);
            assert_eq!(no_output.prod_all(), 1 as $t, "no-output prod_all");
            assert!(no_output.sum_axes(0).to_vec().is_empty());
            assert_eq!(no_output.sum_axes(1).to_vec(), vec![0 as $t; 2]);
            assert!(no_output.prod_axes(0).to_vec().is_empty());
            assert_eq!(no_output.prod_axes(1).to_vec(), vec![1 as $t; 2], "no-output prod axis 1");

            let trace = rt::asarray((vec![1 as $t, 2, 3, 4, 5, 6, 7, 8, 9], [3, 3].c(), &dev));
            assert_eq!(rt::trace(&trace, ()).to_scalar(), 15 as $t);
            assert_eq!(rt::trace(&trace, 1).to_scalar(), 8 as $t);
            assert_eq!(rt::trace(&trace, -1).to_scalar(), 12 as $t);
            assert_eq!(rt::trace(&trace, 5).to_scalar(), 0 as $t);
            let stacked = rt::asarray((vec![1 as $t, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2].c(), &dev));
            assert_eq!(rt::trace(&stacked, ()).to_vec(), vec![5 as $t, 13 as $t]);
            let wrapped_trace = rt::asarray((vec![max, 0 as $t, 0 as $t, 1 as $t], [2, 2].c(), &dev));
            assert_eq!(rt::trace(&wrapped_trace, ()).to_scalar(), $sum_wrap);
            let empty_trace: Tensor<$t, _, _> = rt::zeros(([0, 3], &dev));
            assert_eq!(rt::trace(&empty_trace, ()).to_scalar(), 0 as $t);
        }

        #[test]
        fn $split_name() {
            require_cuda!();
            let dev = DeviceCuda::new(0);
            let max = <$t>::MAX;
            let split_prod = 1 as $t;
            let thread_sum = if $unsigned { (<$t>::MAX as u64).wrapping_sub(2047) as $t } else { (-2048i64) as $t };
            let warp_sum = if $unsigned { (<$t>::MAX as u64).wrapping_sub(131071) as $t } else { (-131072i64) as $t };

            // 1024 outputs and split 4 select one thread per output in the combine.
            let thread: Tensor<$t, _, _> = rt::full(([1024, 2048], max, &dev));
            assert!(thread.sum_axes(1).to_vec().iter().all(|&x| x == thread_sum), "thread sum: {thread_sum}");
            assert!(thread.prod_axes(1).to_vec().iter().all(|&x| x == split_prod));
            assert!(thread.min_axes(1).to_vec().iter().all(|&x| x == max));
            assert!(thread.max_axes(1).to_vec().iter().all(|&x| x == max));

            // Eight outputs and split 512 select a warp per output in the combine.
            let warp: Tensor<$t, _, _> = rt::full(([131072, 8], max, &dev));
            assert!(warp.sum_axes(0).to_vec().iter().all(|&x| x == warp_sum), "warp sum: {warp_sum}");
            assert!(warp.prod_axes(0).to_vec().iter().all(|&x| x == split_prod));
            assert!(warp.min_axes(0).to_vec().iter().all(|&x| x == max));
            assert!(warp.max_axes(0).to_vec().iter().all(|&x| x == max));
        }
    };
}

integer_reduction_tests!(reduce_i8, reduce_i8_split, i8, -128, 127, vec![-4i8, -3, -2, -1], false, -128i8, -2i8, -2i8);
integer_reduction_tests!(
    reduce_i16,
    reduce_i16_split,
    i16,
    -32768,
    32767,
    vec![-4i16, -3, -2, -1],
    false,
    -32768i16,
    -2i16,
    -2i16
);
integer_reduction_tests!(
    reduce_i32,
    reduce_i32_split,
    i32,
    -2147483647 - 1,
    2147483647,
    vec![-4i32, -3, -2, -1],
    false,
    -2147483647 - 1,
    -2i32,
    -2i32
);
integer_reduction_tests!(
    reduce_i64,
    reduce_i64_split,
    i64,
    -9223372036854775807i64 - 1,
    9223372036854775807i64,
    vec![-4i64, -3, -2, -1],
    false,
    -9223372036854775807i64 - 1,
    -2i64,
    -2i64
);
integer_reduction_tests!(
    reduce_isize,
    reduce_isize_split,
    isize,
    isize::MIN,
    isize::MAX,
    vec![-4isize, -3, -2, -1],
    false,
    isize::MIN,
    -2isize,
    -2isize
);
integer_reduction_tests!(reduce_u8, reduce_u8_split, u8, 0, 255, vec![0u8, 0, 1, 2], true, 0u8, 254u8, 254u8);
integer_reduction_tests!(
    reduce_u16,
    reduce_u16_split,
    u16,
    0,
    65535,
    vec![0u16, 0, 1, 2],
    true,
    0u16,
    65534u16,
    65534u16
);
integer_reduction_tests!(
    reduce_u32,
    reduce_u32_split,
    u32,
    0,
    4294967295,
    vec![0u32, 0, 1, 2],
    true,
    0u32,
    4294967294u32,
    4294967294u32
);
integer_reduction_tests!(
    reduce_u64,
    reduce_u64_split,
    u64,
    0,
    18446744073709551615,
    vec![0u64, 0, 1, 2],
    true,
    0u64,
    18446744073709551614u64,
    18446744073709551614u64
);
integer_reduction_tests!(
    reduce_usize,
    reduce_usize_split,
    usize,
    0,
    usize::MAX,
    vec![0usize, 0, 1, 2],
    true,
    0usize,
    usize::MAX - 1,
    usize::MAX - 1
);

#[test]
fn count_half_bits_signed_zero_nan_axes_and_empty() {
    require_cuda!();
    let dev = DeviceCuda::new(0);
    let f = rt::asarray((
        vec![
            half::f16::from_bits(1),
            half::f16::from_bits(0x8000),
            half::f16::from_bits(0),
            half::f16::NAN,
            half::f16::from_f32(2.0),
            half::f16::from_bits(0x8000),
        ],
        [2, 3].c(),
        &dev,
    ));
    assert_eq!(f.count_nonzero(), 3);
    assert_eq!(f.count_nonzero_axes(0).to_vec(), vec![2, 1, 0]);
    assert_eq!(f.count_nonzero_axes(1).to_vec(), vec![1, 2]);
    let empty = rt::asarray((Vec::<half::f16>::new(), &dev));
    assert_eq!(empty.count_nonzero(), 0);
    assert_eq!(empty.count_nonzero_axes(None).to_scalar(), 0);

    let b = rt::asarray((
        vec![
            half::bf16::from_bits(1),
            half::bf16::from_bits(0x8000),
            half::bf16::from_bits(0),
            half::bf16::NAN,
            half::bf16::from_f32(2.0),
            half::bf16::from_bits(0x8000),
        ],
        [2, 3].c(),
        &dev,
    ));
    assert_eq!(b.count_nonzero(), 3);
    assert_eq!(b.count_nonzero_axes(0).to_vec(), vec![2, 1, 0]);
    assert_eq!(b.count_nonzero_axes(1).to_vec(), vec![1, 2]);
    let empty = rt::asarray((Vec::<half::bf16>::new(), &dev));
    assert_eq!(empty.count_nonzero(), 0);
    assert_eq!(empty.count_nonzero_axes(None).to_scalar(), 0);
}

#[test]
fn count_complex_tiny_components() {
    require_cuda!();
    let dev = DeviceCuda::new(0);
    let c32 = rt::asarray((
        vec![num::Complex::new(1e-30f32, 0.0), num::Complex::new(0.0, -1e-30), num::Complex::new(0.0, 0.0)],
        &dev,
    ));
    assert_eq!(c32.count_nonzero(), 2);
    let c64 = rt::asarray((
        vec![num::Complex::new(1e-300f64, 0.0), num::Complex::new(0.0, -1e-300), num::Complex::new(0.0, 0.0)],
        &dev,
    ));
    assert_eq!(c64.count_nonzero(), 2);
}
