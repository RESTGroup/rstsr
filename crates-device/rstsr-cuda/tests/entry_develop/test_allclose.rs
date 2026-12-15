//! The fused `allclose_all` kernel against CPU ground truth: arbitrary
//! operand layouts (broadcast, transposed, stepped, flipped, offset,
//! all-stride-0, rank-generic fallback), mixed dtypes, tolerance
//! asymmetry, and `equal_nan` semantics. `allclose_axes` stays
//! `unimplemented!` here exactly as on the CPU devices, and no tensor-tier
//! surface reaches it.

use crate::backend::prelude_dev::*;
use crate::backend::registry::is_available;
use num::Complex;
use rstsr::prelude::*;

macro_rules! require_device {
    () => {
        if !is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
    };
}

/// Deterministic values in `[1, 2)`: bounded away from zero so the default
/// tolerances (`rtol = 1e-5` scales with `|b| >= 1`) stay predictable.
fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            1.0 + ((s >> 33) % 1000) as f64 / 1000.0
        })
        .collect()
}

/// `a + delta` elementwise (the near-miss operand).
fn plus(data: &[f64], delta: f64) -> Vec<f64> {
    data.iter().map(|&v| v + delta).collect()
}

#[test]
fn tolerance_semantics_and_asymmetry() {
    require_device!();
    let d = DeviceCuda::new(0);

    // |diff| == atol boundary: exactly atol is close
    let a = rt::asarray((vec![1.0, 2.0, 3.0], &d));
    let b = rt::asarray((vec![1.0, 2.0, 3.0 + 1.0e-8], &d));
    assert!(rt::allclose(&a, &b, None));

    // rtol asymmetry: with rtol = 1e-2, diff = 1.005e-2 sits above
    // atol + rtol*|a| = 1.000001e-2 but below atol + rtol*|b| = 1.0010051e-2
    // (b is the reference), so only one comparison order is close
    let a = rt::asarray((vec![1.0], &d));
    let b = rt::asarray((vec![1.01005], &d));
    assert!(rt::allclose(&a, &b, (1.0e-2, 1.0e-8)));
    assert!(!rt::allclose(&b, &a, (1.0e-2, 1.0e-8)));

    // custom rtol only: element 0 (diff 5e-3, |b| ~ 100) tolerates rtol
    // 1e-4 but not 1e-5; element 1 (diff 9e-5) tolerates only the wide one
    let a = rt::asarray((vec![100.0, 1.0], &d));
    let b = rt::asarray((vec![100.005, 1.00009], &d));
    assert!(rt::allclose(&a, &b, 1.0e-4));
    assert!(!rt::allclose(&a, &b, (1.0e-5, 1.0e-8)));

    // NaN without equal_nan is never close, even NaN to itself
    let n1 = rt::asarray((vec![1.0, f64::NAN], &d));
    let n2 = rt::asarray((vec![1.0, f64::NAN], &d));
    assert!(!rt::allclose(&n1, &n2, None));
    assert!(rt::allclose(&n1, &n2, (1.0e-5, 1.0e-8, true)));
    // NaN against a finite value stays false with equal_nan
    let f = rt::asarray((vec![1.0, 2.0], &d));
    assert!(!rt::allclose(&n1, &f, (1.0e-5, 1.0e-8, true)));
}

#[test]
fn broadcast_shapes() {
    require_device!();
    let d = DeviceCuda::new(0);
    let c = DeviceCpu::default();

    // constant data: broadcast pairs a[i,0,k] with b[j,k] for every (i, j),
    // so every element of `a` must be close to every element of `b`
    let da = vec![1.5; 12];
    let a = rt::asarray((da.clone(), [4, 1, 3], &d));
    let b = rt::asarray((plus(&da, 5.0e-6), [2, 3], &d));
    let want = {
        let a_cpu = rt::asarray((da.clone(), [4, 1, 3], &c));
        let b_cpu = rt::asarray((plus(&da, 5.0e-6), [2, 3], &c));
        rt::allclose(&a_cpu, &b_cpu, None)
    };
    assert!(want);
    assert_eq!(rt::allclose(&a, &b, None), want);
    // unrelated constants: the broadcast compares everything, so false
    let far = rt::asarray((vec![1.9; 6], [2, 3], &d));
    assert!(!rt::allclose(&a, &far, None));

    // all-stride-0 operand: a broadcast view of a scalar
    let s = rt::asarray((vec![0.5], &d));
    let sb = s.broadcast_to(vec![1, 4, 3]);
    let cmat = rt::asarray((vec![0.5_f64; 12], [4, 3], &d));
    assert!(rt::allclose(&cmat, &sb, None));
    let s2 = rt::asarray((vec![0.9], &d));
    let sb2 = s2.broadcast_to(vec![1, 4, 3]);
    assert!(!rt::allclose(&cmat, &sb2, None));
}

#[test]
fn strided_and_flipped_views() {
    require_device!();
    let d = DeviceCuda::new(0);
    let c = DeviceCpu::default();

    let base = data(24, 11);
    let a = rt::asarray((base.clone(), [4, 6], &d));

    // stepped columns on both operands (second base is a near-miss)
    let sa = a.i((slice!(None, None, 1), slice!(None, None, 2)));
    let b_owner = rt::asarray((plus(&base, 5.0e-6), [4, 6], &d));
    let sb = b_owner.i((slice!(None, None, 1), slice!(None, None, 2)));
    let want = {
        let a_cpu = rt::asarray((base.clone(), [4, 6], &c));
        let b_cpu = rt::asarray((plus(&base, 5.0e-6), [4, 6], &c));
        rt::allclose(
            a_cpu.i((slice!(None, None, 1), slice!(None, None, 2))),
            b_cpu.i((slice!(None, None, 1), slice!(None, None, 2))),
            None,
        )
    };
    assert!(want);
    assert_eq!(rt::allclose(&sa, &sb, None), want);

    // negative strides via flip
    let fa = a.flip(0);
    let fb = a.flip(1);
    let want = {
        let a_cpu = rt::asarray((base.clone(), [4, 6], &c));
        rt::allclose(a_cpu.flip(0), a_cpu.flip(1), None)
    };
    assert_eq!(rt::allclose(&fa, &fb, None), want);

    // offset view: equal to itself, not close to an elementwise near-miss
    let va = a.i((1.., 1..));
    assert!(rt::allclose(&va, &va, None));
    let nb_owner = rt::asarray((plus(&base, 1.0e-3), [4, 6], &d));
    let nb = nb_owner.i((1.., 1..));
    assert!(!rt::allclose(&va, &nb, None));
}

#[test]
fn rank_generic_fallback() {
    require_device!();
    let d = DeviceCuda::new(0);

    // 6 unsquashable axes (fully reversed strides) exceeds the 4-axis
    // parameterized walk: both operands take the rank-generic kernel
    let da = data(729, 13);
    let a_owner = rt::asarray((da.clone(), [3, 3, 3, 3, 3, 3], &d));
    let a = a_owner.transpose([5, 4, 3, 2, 1, 0]);
    // same permutation on the near-miss operand: pairing stays elementwise
    let b_owner = rt::asarray((plus(&da, 5.0e-6), [3, 3, 3, 3, 3, 3], &d));
    let b = b_owner.transpose([5, 4, 3, 2, 1, 0]);
    assert!(rt::allclose(&a, &b, None));
    let b_miss_owner = rt::asarray((plus(&da, 1.0e-3), [3, 3, 3, 3, 3, 3], &d));
    let b = b_miss_owner.transpose([5, 4, 3, 2, 1, 0]);
    assert!(!rt::allclose(&a, &b, None));

    // generic operand against a planned one: a contiguous buffer holding
    // the permuted data pairs elementwise with the transposed view
    let mut permuted = vec![0.0; 729];
    for (lin, slot) in permuted.iter_mut().enumerate() {
        let mut rest = lin;
        let mut idx = [0usize; 6];
        for k in (0..6).rev() {
            idx[k] = rest % 3;
            rest /= 3;
        }
        *slot = da[idx[5] * 243 + idx[4] * 81 + idx[3] * 27 + idx[2] * 9 + idx[1] * 3 + idx[0]];
    }
    let mixed = rt::asarray((plus(&permuted, 5.0e-6), [3, 3, 3, 3, 3, 3], &d));
    assert!(rt::allclose(&a, &mixed, None));
}

#[test]
fn beyond_grid_cap_and_early_miss() {
    require_device!();
    let d = DeviceCuda::new(0);

    // 131072 elements -> 4096 warps, capped at MAX_BLOCKS = 1024 blocks:
    // the grid-stride loop must cover the tail
    let n = 131072;
    let da = data(n, 17);
    let a = rt::asarray((da.clone(), [n], &d));
    let b = rt::asarray((da.clone(), [n], &d));
    assert!(rt::allclose(&a, &b, None));

    // a miss in the last element (covered only past the cap)
    let mut tail = da.clone();
    let last = n - 1;
    tail[last] += 1.0;
    let b = rt::asarray((tail, [n], &d));
    assert!(!rt::allclose(&a, &b, None));

    // a miss in the first element
    let mut head = da.clone();
    head[0] += 1.0;
    let b = rt::asarray((head, [n], &d));
    assert!(!rt::allclose(&a, &b, None));
}

#[test]
fn mixed_dtypes() {
    require_device!();
    let d = DeviceCuda::new(0);

    let da: Vec<f32> = data(8, 19).iter().map(|&v| v as f32).collect();
    let a32 = rt::asarray((da.clone(), [2, 4], &d));
    let a64 = rt::asarray((da.iter().map(|&v| v as f64).collect::<Vec<_>>(), [2, 4], &d));
    // f32 against its exact f64 widening: promote, then compare
    assert!(rt::allclose(&a32, &a64, None));

    let b64 = rt::asarray((da.iter().map(|&v| (v as f64 + 1.0e-4) as f32 as f64).collect::<Vec<_>>(), [2, 4], &d));
    assert!(!rt::allclose(&a64, &b64, None));

    // integers against float: promoted before the comparison
    let ai = rt::asarray((vec![1_i32, 2, 3, 4], [2, 2], &d));
    let af = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2], &d));
    assert!(rt::allclose(&ai, &af, None));
    let af = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.5], [2, 2], &d));
    assert!(!rt::allclose(&ai, &af, None));

    // complex vs real, complex vs complex, and component NaN
    let z = rt::asarray((vec![Complex::new(1.0, 2.0), Complex::new(3.0, -4.0)], &d));
    let zr = rt::asarray((vec![1.0_f64, 3.0], &d));
    assert!(!rt::allclose(&z, &zr, None));
    let z2 = rt::asarray((vec![Complex::new(1.0, 2.0), Complex::new(3.0, -4.0)], &d));
    assert!(rt::allclose(&z, &z2, None));
    let zn = rt::asarray((vec![Complex::new(f64::NAN, 2.0), Complex::new(3.0, -4.0)], &d));
    let zn2 = rt::asarray((vec![Complex::new(f64::NAN, 2.0), Complex::new(3.0, -4.0)], &d));
    assert!(!rt::allclose(&z, &zn, (1.0e-5, 1.0e-8, true)));
    assert!(rt::allclose(&zn, &zn2, (1.0e-5, 1.0e-8, true)));
}

#[test]
fn integer_operands_use_magnitude() {
    require_device!();
    let d = DeviceCuda::new(0);
    let c = DeviceCpu::default();

    // signed `a < b`: |a - b| must be a magnitude (a negative difference
    // would satisfy `diff <= atol + rtol*|b|` for any tolerance)
    let (a, b) = (vec![-3_i32, 1, -10, 7], vec![2_i32, 3, -5, 7]);
    for (rtol, atol, want) in [(0.0, 0.0, false), (0.0, 4.0, false), (0.0, 5.0, true)] {
        let got = rt::allclose(rt::asarray((a.clone(), &d)), rt::asarray((b.clone(), &d)), (rtol, atol));
        let cpu = rt::allclose(rt::asarray((a.clone(), &c)), rt::asarray((b.clone(), &c)), (rtol, atol));
        assert_eq!(got, want);
        assert_eq!(got, cpu);
    }

    // unsigned `a < b`: no wraparound; |1 - 3| = 2 is within atol = 2 only
    let (a, b) = (vec![1_u8, 5, 7], vec![3_u8, 5, 7]);
    for (rtol, atol, want) in [(0.0, 1.0, false), (0.0, 2.0, true)] {
        let got = rt::allclose(rt::asarray((a.clone(), &d)), rt::asarray((b.clone(), &d)), (rtol, atol));
        let cpu = rt::allclose(rt::asarray((a.clone(), &c)), rt::asarray((b.clone(), &c)), (rtol, atol));
        assert_eq!(got, want);
        assert_eq!(got, cpu);
    }
}

#[test]
fn zero_size_refused() {
    require_device!();
    let d = DeviceCuda::new(0);
    let a: Tensor<f64, _, _> = rt::zeros(([0], &d));
    let b: Tensor<f64, _, _> = rt::zeros(([0], &d));
    assert!(rt::allclose_f(&a, &b, None).is_err());
}
