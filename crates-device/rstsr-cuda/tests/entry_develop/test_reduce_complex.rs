//! Complex fold rows of the reduction kernel: `sum`/`prod`/`mean` accumulate in a struct, `l2_norm`
//! in the operand's real part. Every case is checked against the CPU device on the same fixture,
//! with a tolerance, because the tree reorders the folds.

use crate::backend::prelude_dev::*;
use rstsr::prelude::*;

#[allow(non_camel_case_types)]
type c64 = num::Complex<f64>;

/// Host values of a device reduction result, the same single D2H copy the linalg corpus uses.
fn host_vec<T, R, D>(t: &TensorAny<R, T, DeviceCuda, D>) -> Vec<T>
where
    T: crate::backend::dtype::CudaDType,
    R: DataAPI<Data = <DeviceCuda as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    DeviceCuda: DeviceToCpuAPI<T>,
{
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

fn data_c64() -> Vec<c64> {
    vec![
        c64::new(1.0, 2.0),
        c64::new(-3.0, 0.5),
        c64::new(0.25, -1.5),
        c64::new(4.0, 0.0),
        c64::new(-0.75, 2.25),
        c64::new(1.5, -0.5),
        c64::new(-2.0, -2.0),
        c64::new(0.5, 3.0),
        c64::new(3.25, -0.25),
        c64::new(-1.0, 1.0),
        c64::new(2.5, 0.75),
        c64::new(-4.0, -1.25),
    ]
}

fn close_c64(name: &str, got: c64, want: c64) {
    let scale = 1.0 + want.norm();
    assert!((got - want).norm() <= 1e-12 * scale, "{name}: got {got:?}, want {want:?}");
}

fn close_f64(name: &str, got: f64, want: f64) {
    let scale = 1.0 + want.abs();
    assert!((got - want).abs() <= 1e-12 * scale, "{name}: got {got}, want {want}");
}

fn close_c32(name: &str, got: num::Complex<f32>, want: num::Complex<f32>) {
    let scale = 1.0 + want.norm();
    assert!((got - want).norm() <= 1e-5 * scale, "{name}: got {got:?}, want {want:?}");
}

#[test]
fn reduce_complex_matches_cpu() {
    if !crate::backend::registry::is_available() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let data = data_c64();
    let a = rt::asarray((data.clone(), [3, 4].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [3, 4].c(), &cpu)).into_dim::<Ix2>();

    let sum: c64 = rt::sum_f(a.view()).rstsr_unwrap();
    let sum_cpu: c64 = rt::sum_f(b.view()).rstsr_unwrap();
    close_c64("sum", sum, sum_cpu);
    let prod: c64 = rt::prod_f(a.view()).rstsr_unwrap();
    let prod_cpu: c64 = rt::prod_f(b.view()).rstsr_unwrap();
    close_c64("prod", prod, prod_cpu);
    let mean: c64 = rt::mean_f(a.view()).rstsr_unwrap();
    let mean_cpu: c64 = rt::mean_f(b.view()).rstsr_unwrap();
    close_c64("mean", mean, mean_cpu);
    let l2: f64 = rt::l2_norm_f(a.view()).rstsr_unwrap();
    let l2_cpu: f64 = rt::l2_norm_f(b.view()).rstsr_unwrap();
    close_f64("l2_norm", l2, l2_cpu);

    // axes forms: one output per surviving index, so the keep map and the strided plan are used
    let s0 = host_vec(&rt::sum_with_args_f(a.view(), (0, false)).rstsr_unwrap());
    let s0_cpu = rt::sum_with_args_f(b.view(), (0, false)).rstsr_unwrap().to_vec();
    assert_eq!(s0.len(), s0_cpu.len(), "sum axis 0 length");
    for (i, (g, w)) in s0.iter().zip(s0_cpu.iter()).enumerate() {
        close_c64(&format!("sum axis 0 [{i}]"), *g, *w);
    }
    let p1 = host_vec(&rt::prod_with_args_f(a.view(), (1, false)).rstsr_unwrap());
    let p1_cpu = rt::prod_with_args_f(b.view(), (1, false)).rstsr_unwrap().to_vec();
    assert_eq!(p1.len(), p1_cpu.len(), "prod axis 1 length");
    for (i, (g, w)) in p1.iter().zip(p1_cpu.iter()).enumerate() {
        close_c64(&format!("prod axis 1 [{i}]"), *g, *w);
    }
    let m0 = host_vec(&rt::mean_with_args_f(a.view(), (0, false)).rstsr_unwrap());
    let m0_cpu = rt::mean_with_args_f(b.view(), (0, false)).rstsr_unwrap().to_vec();
    assert_eq!(m0.len(), m0_cpu.len(), "mean axis 0 length");
    for (i, (g, w)) in m0.iter().zip(m0_cpu.iter()).enumerate() {
        close_c64(&format!("mean axis 0 [{i}]"), *g, *w);
    }

    // a strided operand (transposed view) folds the same values
    let l2_t: f64 = rt::l2_norm_f(a.view().t()).rstsr_unwrap();
    let l2_t_cpu: f64 = rt::l2_norm_f(b.view().t()).rstsr_unwrap();
    close_f64("l2_norm transposed", l2_t, l2_t_cpu);
    let sum_t: c64 = rt::sum_f(a.view().t()).rstsr_unwrap();
    let sum_t_cpu: c64 = rt::sum_f(b.view().t()).rstsr_unwrap();
    close_c64("sum transposed", sum_t, sum_t_cpu);

    // the empty-input mean is 0/0, on both devices
    let z = rt::zeros_f(([0, 3].c(), &dev)).unwrap().into_dim::<Ix2>();
    let z_cpu = rt::zeros_f(([0, 3].c(), &cpu)).unwrap().into_dim::<Ix2>();
    let got: c64 = rt::mean_f(z.view()).rstsr_unwrap();
    let want: c64 = rt::mean_f(z_cpu.view()).rstsr_unwrap();
    assert!(got.is_nan() && want.is_nan(), "empty mean: got {got:?}, want {want:?}");
}

#[test]
fn reduce_var_std_complex_matches_cpu() {
    if !crate::backend::registry::is_available() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let data = data_c64();
    let a = rt::asarray((data.clone(), [3, 4].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [3, 4].c(), &cpu)).into_dim::<Ix2>();

    // The pair accumulator is the operand's own type; the result is its real part, as on the CPU.
    let var: f64 = rt::var_all_f(a.view()).rstsr_unwrap();
    let var_cpu: f64 = rt::var_all_f(b.view()).rstsr_unwrap();
    close_f64("var", var, var_cpu);
    let std: f64 = rt::std_all_f(a.view()).rstsr_unwrap();
    let std_cpu: f64 = rt::std_all_f(b.view()).rstsr_unwrap();
    close_f64("std", std, std_cpu);

    let v0 = host_vec(&rt::var_axes_f(a.view(), 0).rstsr_unwrap());
    let v0_cpu = rt::var_axes_f(b.view(), 0).rstsr_unwrap().to_vec();
    assert_eq!(v0.len(), v0_cpu.len(), "var axis 0 length");
    for (i, (g, w)) in v0.iter().zip(v0_cpu.iter()).enumerate() {
        close_f64(&format!("var axis 0 [{i}]"), *g, *w);
    }

    // A strided operand and the array-api correction factor take the same path.
    let vt = host_vec(&rt::std_axes_f(a.view().t(), 1).rstsr_unwrap());
    let vt_cpu = rt::std_axes_f(b.view().t(), 1).rstsr_unwrap().to_vec();
    assert_eq!(vt.len(), vt_cpu.len(), "std axis 1 transposed length");
    for (i, (g, w)) in vt.iter().zip(vt_cpu.iter()).enumerate() {
        close_f64(&format!("std axis 1 transposed [{i}]"), *g, *w);
    }
    let corr: f64 = rt::var_with_args_f(a.view(), VarArgs { correction: Some(1.0), ..Default::default() })
        .rstsr_unwrap()
        .to_scalar();
    let corr_cpu: f64 = rt::var_with_args_f(b.view(), VarArgs { correction: Some(1.0), ..Default::default() })
        .rstsr_unwrap()
        .to_scalar();
    close_f64("var correction 1", corr, corr_cpu);

    // An empty input is `0/0 - 0` on both sides.
    let z: Tensor<c64, DeviceCuda, Ix2> = rt::zeros_f(([0, 3].c(), &dev)).unwrap().into_dim::<Ix2>();
    let z_cpu: Tensor<c64, DeviceCpuSerial, Ix2> = rt::zeros_f(([0, 3].c(), &cpu)).unwrap().into_dim::<Ix2>();
    let got: f64 = rt::var_all_f(z.view()).rstsr_unwrap();
    let want: f64 = rt::var_all_f(z_cpu.view()).rstsr_unwrap();
    assert!(got.is_nan() && want.is_nan(), "empty var: got {got}, want {want}");
}

#[test]
fn reduce_complex_f32_matches_cpu() {
    if !crate::backend::registry::is_available() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let data: Vec<num::Complex<f32>> =
        data_c64().into_iter().map(|z| num::Complex::new(z.re as f32, z.im as f32)).collect();
    let a = rt::asarray((data.clone(), [3, 4].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [3, 4].c(), &cpu)).into_dim::<Ix2>();

    let sum: num::Complex<f32> = rt::sum_f(a.view()).rstsr_unwrap();
    let sum_cpu: num::Complex<f32> = rt::sum_f(b.view()).rstsr_unwrap();
    assert!((sum - sum_cpu).norm() <= 1e-5 * (1.0 + sum_cpu.norm()), "c32 sum: got {sum:?}, want {sum_cpu:?}");
    let l2: f32 = rt::l2_norm_f(a.view()).rstsr_unwrap();
    let l2_cpu: f32 = rt::l2_norm_f(b.view()).rstsr_unwrap();
    assert!((l2 - l2_cpu).abs() <= 1e-5 * (1.0 + l2_cpu.abs()), "c32 l2_norm: got {l2}, want {l2_cpu}");
}

/// The large-shape entry templates: a 64-element fold crosses the 32-lane
/// stage-2 boundary, the 4096-element fold takes the U4 unroll, and eight
/// outputs take the one-lane entry. None of these shapes reaches
/// `choose_split`'s work gate, so the split and combine kernels are covered by
/// the test below; the 12-element fixture above compiles none of them.
#[test]
fn reduce_complex_large_shapes_cover_the_templates() {
    if !crate::backend::registry::is_available() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let data: Vec<c64> = (0..4096)
        .map(|i| {
            let x = i as f64;
            c64::new((x * 0.37).sin() + 0.5, (x * 0.11).cos() - 0.25)
        })
        .collect();
    let a = rt::asarray((data.clone(), [64, 64].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [64, 64].c(), &cpu)).into_dim::<Ix2>();

    // 4096 contracted elements, one block: the U4 unroll; split stays 1 (under the work gate)
    let sum: c64 = rt::sum_f(a.view()).rstsr_unwrap();
    let sum_cpu: c64 = rt::sum_f(b.view()).rstsr_unwrap();
    close_c64("4096 sum", sum, sum_cpu);
    let l2: f64 = rt::l2_norm_f(a.view()).rstsr_unwrap();
    let l2_cpu: f64 = rt::l2_norm_f(b.view()).rstsr_unwrap();
    close_f64("4096 l2_norm", l2, l2_cpu);
    let mean: c64 = rt::mean_f(a.view()).rstsr_unwrap();
    let mean_cpu: c64 = rt::mean_f(b.view()).rstsr_unwrap();
    close_c64("4096 mean", mean, mean_cpu);

    // 64 contracted elements: the stage-2 template (> 32 lanes)
    let c = rt::asarray((data_c64(), [4, 3].c(), &dev)).into_dim::<Ix2>();
    let c_cpu = rt::asarray((data_c64(), [4, 3].c(), &cpu)).into_dim::<Ix2>();
    let small: c64 = rt::sum_f(c.view()).rstsr_unwrap();
    let small_cpu: c64 = rt::sum_f(c_cpu.view()).rstsr_unwrap();
    close_c64("12 sum", small, small_cpu);
    let stage2 = rt::asarray(((0..64).map(|i| c64::new(i as f64, -(i as f64))).collect::<Vec<_>>(), [8, 8].c(), &dev))
        .into_dim::<Ix2>();
    let stage2_cpu =
        rt::asarray(((0..64).map(|i| c64::new(i as f64, -(i as f64))).collect::<Vec<_>>(), [8, 8].c(), &cpu))
            .into_dim::<Ix2>();
    let got: c64 = rt::sum_f(stage2.view()).rstsr_unwrap();
    let want: c64 = rt::sum_f(stage2_cpu.view()).rstsr_unwrap();
    close_c64("64 sum", got, want);

    // eight outputs at one lane each: 2^15 contracted work is under the gate, so split stays 1
    // and no combine kernel launches
    let wide: Vec<c64> = (0..4096 * 8)
        .map(|i| {
            let x = i as f64;
            c64::new((x * 0.07).sin(), (x * 0.13).cos())
        })
        .collect();
    let w = rt::asarray((wide.clone(), [4096, 8].c(), &dev)).into_dim::<Ix2>();
    let w_cpu = rt::asarray((wide, [4096, 8].c(), &cpu)).into_dim::<Ix2>();
    let got = host_vec(&rt::sum_with_args_f(w.view(), (0, false)).rstsr_unwrap());
    let want = rt::sum_with_args_f(w_cpu.view(), (0, false)).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), want.len(), "eight outputs");
    assert_eq!(got.len(), 8);
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c64(&format!("wide sum [{i}]"), *g, *w);
    }
}

/// A split reduction combines the per-slice partials in a second kernel, and the
/// combine template follows the output count and the split. `[1024, 2048]` axis 1
/// takes 32 lanes and split 4 (thread combine); `[131072, 8]` axis 0 takes one
/// lane and split 512 (warp combine). `var` repeats both plans with the complex
/// pair accumulator, and c32 repeats them with the f32 complex accumulator.
#[test]
fn reduce_complex_split_covers_both_combine_templates() {
    if !crate::backend::registry::is_available() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let series64 = |n: usize| -> Vec<c64> {
        (0..n)
            .map(|i| {
                let x = i as f64;
                c64::new((x * 0.37).sin() + 0.5, (x * 0.11).cos() - 0.25)
            })
            .collect()
    };
    let series32 = |n: usize| -> Vec<num::Complex<f32>> {
        (0..n)
            .map(|i| {
                let x = i as f32;
                num::Complex::new((x * 0.37).sin() + 0.5, (x * 0.11).cos() - 0.25)
            })
            .collect()
    };
    let close_c32 = |name: &str, got: num::Complex<f32>, want: num::Complex<f32>| {
        assert!((got - want).norm() <= 1e-3 * (1.0 + want.norm()), "{name}: got {got:?}, want {want:?}");
    };

    // 32 lanes (the in-kernel warp tree), split 4 over 1024 outputs: the thread combine
    let data = series64(1024 * 2048);
    let a = rt::asarray((data.clone(), [1024, 2048].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [1024, 2048].c(), &cpu)).into_dim::<Ix2>();
    let got = host_vec(&rt::sum_with_args_f(a.view(), (1, false)).rstsr_unwrap());
    let want = rt::sum_with_args_f(b.view(), (1, false)).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 1024, "thread-combine sum length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c64(&format!("thread-combine sum [{i}]"), *g, *w);
    }
    let got = host_vec(&rt::l2_norm_axes_f(a.view(), 1).rstsr_unwrap());
    let want = rt::l2_norm_axes_f(b.view(), 1).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 1024, "thread-combine l2_norm length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_f64(&format!("thread-combine l2_norm [{i}]"), *g, *w);
    }
    let got = host_vec(&rt::var_axes_f(a.view(), 1).rstsr_unwrap());
    let want = rt::var_axes_f(b.view(), 1).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 1024, "thread-combine var length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_f64(&format!("thread-combine var [{i}]"), *g, *w);
    }

    // one lane, split 512 over eight outputs: the warp combine
    let data = series64(131072 * 8);
    let a = rt::asarray((data.clone(), [131072, 8].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [131072, 8].c(), &cpu)).into_dim::<Ix2>();
    let got = host_vec(&rt::sum_with_args_f(a.view(), (0, false)).rstsr_unwrap());
    let want = rt::sum_with_args_f(b.view(), (0, false)).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 8, "warp-combine sum length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c64(&format!("warp-combine sum [{i}]"), *g, *w);
    }
    let got = host_vec(&rt::var_axes_f(a.view(), 0).rstsr_unwrap());
    let want = rt::var_axes_f(b.view(), 0).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 8, "warp-combine var length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_f64(&format!("warp-combine var [{i}]"), *g, *w);
    }

    // c32 takes the same two plans with the f32 complex accumulator
    let data = series32(1024 * 2048);
    let a = rt::asarray((data.clone(), [1024, 2048].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [1024, 2048].c(), &cpu)).into_dim::<Ix2>();
    let got = host_vec(&rt::sum_with_args_f(a.view(), (1, false)).rstsr_unwrap());
    let want = rt::sum_with_args_f(b.view(), (1, false)).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 1024, "c32 thread-combine sum length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("c32 thread-combine sum [{i}]"), *g, *w);
    }
    let data = series32(131072 * 8);
    let a = rt::asarray((data.clone(), [131072, 8].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((data, [131072, 8].c(), &cpu)).into_dim::<Ix2>();
    let got = host_vec(&rt::sum_with_args_f(a.view(), (0, false)).rstsr_unwrap());
    let want = rt::sum_with_args_f(b.view(), (0, false)).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), 8, "c32 warp-combine sum length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("c32 warp-combine sum [{i}]"), *g, *w);
    }
}

#[test]
fn reduce_dtype_real_bool_and_integer_to_complex() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    let real = rt::asarray((vec![1.0f64, -2.0, 0.5, 3.0], &dev));
    let real_cpu = rt::asarray((vec![1.0f64, -2.0, 0.5, 3.0], &cpu));
    close_c64(
        "real -> c64 sum",
        real.sum_with_dtype::<c64>(()).to_scalar(),
        real_cpu.sum_with_dtype::<c64>(()).to_scalar(),
    );
    close_c64(
        "real -> c64 prod",
        real.prod_with_dtype::<c64>(()).to_scalar(),
        real_cpu.prod_with_dtype::<c64>(()).to_scalar(),
    );

    let booleans = rt::asarray((vec![true, false, true, true], &dev));
    let booleans_cpu = rt::asarray((vec![true, false, true, true], &cpu));
    close_c64(
        "bool -> c64 sum",
        booleans.sum_with_dtype::<c64>(()).to_scalar(),
        booleans_cpu.sum_with_dtype::<c64>(()).to_scalar(),
    );
    close_c64(
        "bool -> c64 prod",
        booleans.prod_with_dtype::<c64>(()).to_scalar(),
        booleans_cpu.prod_with_dtype::<c64>(()).to_scalar(),
    );

    let integers = rt::asarray((vec![1i32, -2, 3, 4], &dev));
    let integers_cpu = rt::asarray((vec![1i32, -2, 3, 4], &cpu));
    close_c64(
        "int -> c64 sum",
        integers.sum_with_dtype::<c64>(()).to_scalar(),
        integers_cpu.sum_with_dtype::<c64>(()).to_scalar(),
    );
    close_c64(
        "int -> c64 prod",
        integers.prod_with_dtype::<c64>(()).to_scalar(),
        integers_cpu.prod_with_dtype::<c64>(()).to_scalar(),
    );

    let real32 = rt::asarray((vec![1.0f32, -2.0, 0.5, 3.0], &dev));
    let real32_cpu = rt::asarray((vec![1.0f32, -2.0, 0.5, 3.0], &cpu));
    close_c32(
        "f32 -> c32 sum",
        real32.sum_with_dtype::<num::Complex<f32>>(()).to_scalar(),
        real32_cpu.sum_with_dtype::<num::Complex<f32>>(()).to_scalar(),
    );
    close_c32(
        "f32 -> c32 prod",
        real32.prod_with_dtype::<num::Complex<f32>>(()).to_scalar(),
        real32_cpu.prod_with_dtype::<num::Complex<f32>>(()).to_scalar(),
    );
}

#[test]
fn reduce_dtype_complex_width_changes_and_empty_identities() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let data: Vec<num::Complex<f32>> =
        data_c64().into_iter().map(|z| num::Complex::new(z.re as f32, z.im as f32)).collect();

    let narrow = rt::asarray((data_c64(), &dev));
    let narrow_cpu = rt::asarray((data_c64(), &cpu));
    close_c32(
        "c64 -> c32 sum",
        narrow.sum_with_dtype::<num::Complex<f32>>(()).to_scalar(),
        narrow_cpu.sum_with_dtype::<num::Complex<f32>>(()).to_scalar(),
    );
    close_c32(
        "c64 -> c32 prod",
        narrow.prod_with_dtype::<num::Complex<f32>>(()).to_scalar(),
        narrow_cpu.prod_with_dtype::<num::Complex<f32>>(()).to_scalar(),
    );

    let widen = rt::asarray((data.clone(), &dev));
    let widen_cpu = rt::asarray((data, &cpu));
    close_c64(
        "c32 -> c64 sum",
        widen.sum_with_dtype::<c64>(()).to_scalar(),
        widen_cpu.sum_with_dtype::<c64>(()).to_scalar(),
    );
    close_c64(
        "c32 -> c64 prod",
        widen.prod_with_dtype::<c64>(()).to_scalar(),
        widen_cpu.prod_with_dtype::<c64>(()).to_scalar(),
    );

    let empty: Tensor<c64, _, _> = rt::zeros(([0, 3].c(), &dev));
    assert_eq!(empty.sum_with_dtype::<num::Complex<f32>>(()).to_scalar(), num::Complex::new(0.0f32, 0.0));
    assert_eq!(empty.prod_with_dtype::<num::Complex<f32>>(()).to_scalar(), num::Complex::new(1.0f32, 0.0));
}

#[test]
fn reduce_dtype_complex_split_covers_both_combine_templates() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    let values: Vec<c64> = (0..1024 * 2048).map(|i| c64::new(((i % 7) as f64) - 3.0, ((i % 5) as f64) - 2.0)).collect();
    let a = rt::asarray((values.clone(), &dev)).into_shape([1024, 2048]);
    let a_cpu = rt::asarray((values, &cpu)).into_shape([1024, 2048]);
    let got = host_vec(&a.sum_with_dtype::<num::Complex<f32>>(1));
    let want = a_cpu.sum_with_dtype::<num::Complex<f32>>(1).to_vec();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("c64 -> c32 thread sum [{i}]"), *g, *w);
    }

    let units = |n: usize| -> Vec<c64> {
        const UNITS: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
        (0..n).map(|i| c64::new(UNITS[i % 4].0 as f64, UNITS[i % 4].1 as f64)).collect()
    };
    let mut values = units(1024 * 2048);
    values[512] = c64::new(2.0, 0.0);
    let a = rt::asarray((values.clone(), &dev)).into_shape([1024, 2048]);
    let a_cpu = rt::asarray((values, &cpu)).into_shape([1024, 2048]);
    let got = host_vec(&a.prod_with_dtype::<num::Complex<f32>>(1));
    let want = a_cpu.prod_with_dtype::<num::Complex<f32>>(1).to_vec();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("c64 -> c32 thread prod [{i}]"), *g, *w);
    }

    let values: Vec<c64> = (0..131072 * 8).map(|i| c64::new(((i % 7) as f64) - 3.0, ((i % 5) as f64) - 2.0)).collect();
    let a = rt::asarray((values.clone(), &dev)).into_shape([131072, 8]);
    let a_cpu = rt::asarray((values, &cpu)).into_shape([131072, 8]);
    let got = host_vec(&a.sum_with_dtype::<num::Complex<f32>>(0));
    let want = a_cpu.sum_with_dtype::<num::Complex<f32>>(0).to_vec();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("c64 -> c32 warp sum [{i}]"), *g, *w);
    }

    let mut values = units(131072 * 8);
    values[256 * 8] = c64::new(2.0, 0.0);
    let a = rt::asarray((values.clone(), &dev)).into_shape([131072, 8]);
    let a_cpu = rt::asarray((values, &cpu)).into_shape([131072, 8]);
    let got = host_vec(&a.prod_with_dtype::<num::Complex<f32>>(0));
    let want = a_cpu.prod_with_dtype::<num::Complex<f32>>(0).to_vec();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("c64 -> c32 warp prod [{i}]"), *g, *w);
    }
}

#[test]
fn reduce_dtype_complex_layouts_and_gapped() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let values: Vec<c64> = (0..64).map(|i| c64::new((i % 9) as f64 - 4.0, (i % 5) as f64 - 2.0)).collect();
    let base_cpu = rt::asarray((values.clone(), &cpu)).into_shape([4, 16]);
    let base = rt::asarray((values, &dev)).into_shape([4, 16]);

    let check = |label: &str,
                 a: &TensorView<'_, c64, DeviceCuda, IxD>,
                 c: &TensorView<'_, c64, DeviceCpuSerial, IxD>,
                 axis: isize| {
        let got = a.sum_with_dtype::<num::Complex<f32>>(axis);
        let want = c.sum_with_dtype::<num::Complex<f32>>(axis);
        assert_eq!(got.shape(), want.shape(), "{label}: shape");
        assert_eq!(got.stride(), want.stride(), "{label}: stride");
        assert_eq!(got.offset(), want.offset(), "{label}: offset");
        let got = host_vec(&got);
        let want = want.to_vec();
        assert_eq!(got.len(), want.len(), "{label}: length");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            close_c32(&format!("{label} [{i}]"), *g, *w);
        }
    };

    check("transposed", &base.swapaxes(0, 1).view(), &base_cpu.swapaxes(0, 1).view(), 1);
    check("reversed", &base.flip(1).view(), &base_cpu.flip(1).view(), 1);
    check(
        "stepped offset",
        &base.i((slice!(None, None, 2), slice!(1, None, 3))).view(),
        &base_cpu.i((slice!(None, None, 2), slice!(1, None, 3))).view(),
        1,
    );
    let broadcast_base_cpu = base_cpu.i((slice!(None, None, 1), slice!(0, 1)));
    let broadcast_cpu = rt::broadcast_to(&broadcast_base_cpu, vec![4, 4]);
    let broadcast_base = base.i((slice!(None, None, 1), slice!(0, 1)));
    let broadcast = rt::broadcast_to(&broadcast_base, vec![4, 4]);
    check("broadcast contracted", &broadcast.view(), &broadcast_cpu.view(), 1);

    let layout = Layout::<IxD>::new(vec![2, 3], vec![12, 2], 7).unwrap();
    let padded_cpu = rt::asarray((values_padded_c64(), &cpu));
    // SAFETY: the largest addressed element is 7 + 12 + 2*2 = 23, within the allocation.
    let padded_cpu = unsafe { Tensor::new_unchecked(padded_cpu.into_data(), layout.clone()) };
    let padded = padded_cpu.to_device(&dev);
    check("padded offset", &padded.view(), &padded_cpu.view(), 0);

    let gapped_vals: Vec<c64> =
        (0..512).map(|i| c64::new((i % 5) as f64 - 2.0, ((i % 3) as f64 - 1.0) * 0.5)).collect();
    let gapped_cpu = rt::asarray((gapped_vals.clone(), &cpu));
    // SAFETY: the largest addressed offset is 3*128 + 7*16 + 7 = 503 < 512.
    let gapped_cpu = unsafe {
        Tensor::new_unchecked(gapped_cpu.into_data(), Layout::<IxD>::new(vec![4, 8, 8], vec![128, 16, 1], 0).unwrap())
    };
    let gapped = rt::asarray((gapped_vals, &dev));
    // SAFETY: same layout and allocation bound as the CPU fixture.
    let gapped = unsafe {
        Tensor::new_unchecked(gapped.into_data(), Layout::<IxD>::new(vec![4, 8, 8], vec![128, 16, 1], 0).unwrap())
    };

    // Gapped contracted block over axes (1, 2): the plan takes the unit j-run plus the strided
    // i-outer map, so both the plain and dtype folds now compute instead of refusing.
    for (label, got, want) in [
        ("gapped sum", host_vec(&gapped.sum_axes([1, 2])), gapped_cpu.sum_axes([1, 2]).to_vec()),
        ("gapped prod", host_vec(&gapped.prod_axes([1, 2])), gapped_cpu.prod_axes([1, 2]).to_vec()),
    ] {
        assert_eq!(got.len(), want.len(), "{label}: length");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            close_c64(&format!("{label} [{i}]"), *g, *w);
        }
    }
    let got = host_vec(&gapped.sum_with_dtype::<num::Complex<f32>>([1, 2]));
    let want = gapped_cpu.sum_with_dtype::<num::Complex<f32>>([1, 2]).to_vec();
    assert_eq!(got.len(), want.len(), "gapped dtype sum: length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("gapped dtype sum [{i}]"), *g, *w);
    }
    let got = host_vec(&gapped.prod_with_dtype::<num::Complex<f32>>([1, 2]));
    let want = gapped_cpu.prod_with_dtype::<num::Complex<f32>>([1, 2]).to_vec();
    assert_eq!(got.len(), want.len(), "gapped dtype prod: length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        close_c32(&format!("gapped dtype prod [{i}]"), *g, *w);
    }
}

fn values_padded_c64() -> Vec<c64> {
    (0..64).map(|i| c64::new((i % 9) as f64 - 4.0, (i % 5) as f64 - 2.0)).collect()
}
