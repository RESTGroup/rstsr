//! Device postprocessing of real GEEV outputs: the vendor writes complex W
//! directly; the LAPACK conjugate-pair representation of real right
//! eigenvectors is expanded into RSTSR's complex columns.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, order_input, order_output, FlatLaunch};
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use num::Complex;

const POST_BODY: &str = r#"
extern "C" __global__ void rstsr_geev_post(
    const int* info, const @OUT@* w, const @R@* vr, @OUT@* v,
    rstsr_usz n, rstsr_usz ldvr,
    rstsr_usz out_row_stride, rstsr_usz out_col_stride)
{
    if (info[0] != 0) return;
    rstsr_usz k = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * n) return;
    rstsr_usz i = k % n;
    rstsr_usz j = k / n;
    @R@ re = vr[i + ldvr * j];
    @OUT@ z(re, 0);
    if (w[j].im > 0 && j + 1 < n) {
        z = @OUT@(re, vr[i + ldvr * (j + 1)]);
    } else if (w[j].im < 0 && j > 0) {
        z = @OUT@(vr[i + ldvr * (j - 1)], -re);
    }
    v[i * out_row_stride + j * out_col_stride] = z;
}
"#;

fn launch<R: CudaDType>(
    device: &DeviceCuda,
    info: &InfoSlot,
    w: &CudaBuffer<Complex<R>>,
    vr: Option<&CudaBuffer<R>>,
    v: Option<*mut Complex<R>>,
    n: usize,
    ldvr: usize,
    out_row_stride: isize,
    out_col_stride: isize,
) -> Result<()>
where
    Complex<R>: CudaDType,
{
    let exec = device.stream();
    let src = assemble_source(
        Complex::<R>::INCLUDES,
        &POST_BODY.replace("@R@", R::CNAME).replace("@OUT@", Complex::<R>::CNAME),
    );
    let key = make_key(device.ordinal_obj(), "rstsr_geev_post", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let grid = (n * n).div_ceil(256).max(1) as u32;
    FlatLaunch::new(exec, &f, 0)
        .explicit_shape((grid, 1, 1), (256, 1, 1))
        .arg_buf(info.buf())
        .arg_buf(w)
        .arg_u64(vr.map_or(0, |p| p.device_ptr() as u64))
        .arg_u64(v.map_or(0, |p| p as u64))
        .arg_u64(n as u64)
        .arg_u64(ldvr as u64)
        .arg_u64(out_row_stride as u64)
        .arg_u64(out_col_stride as u64)
        .launch()
}

/// Expand paired real eigenvectors into the caller's complex view on the
/// device. The write is guarded by the library's `info` and requires
/// non-negative destination strides (the kernel indexes with unsigned
/// arithmetic); absent vector output needs no launch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn postprocess<R: CudaDType>(
    device: &DeviceCuda,
    info: &InfoSlot,
    w: &CudaBuffer<Complex<R>>,
    vr: Option<&CudaBuffer<R>>,
    v: Option<TensorViewMut<'_, Complex<R>, DeviceCuda, Ix2>>,
    n: usize,
    ldvr: usize,
) -> Result<()>
where
    Complex<R>: CudaDType,
{
    let Some(mut v) = v else {
        return Ok(());
    };
    let strides = *v.layout().stride();
    rstsr_assert!(
        strides.iter().all(|&s| s >= 0),
        InvalidLayout,
        "Lapack GEEV: VR strides must be non-negative for the real input path, got {strides:?}"
    )?;
    let exec = device.stream();
    // Input guards cover the enqueue; publish the write to the allocation stream.
    let _destination = order_input(v.raw(), exec)?;
    let _info = order_input(info.buf(), exec)?;
    let _w = order_input(w, exec)?;
    let _vr = vr.map(|buf| order_input(buf, exec)).transpose()?;
    launch(device, info, w, vr, Some(v.as_mut_ptr()), n, ldvr, strides[0], strides[1])?;
    let _publish = order_output(v.raw(), exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::CudaBuffer;
    use crate::event::CudaEvent;
    use crate::kernel::FlatLaunch;
    use crate::linalg::info::InfoRule;
    use cudarc::driver::CudaFunction;
    use rstsr::prelude::*;
    use std::sync::Arc;

    const GATE_BODY: &str = r#"
extern "C" __global__ void rstsr_test_gate(int* flag, rstsr_usz spins) {
    if (flag[0] == 0) flag[0] = 1;
    rstsr_usz i = 0;
    while (flag[0] == 1 && i++ < spins) {}
}
extern "C" __global__ void rstsr_test_release(int* flag) {
    rstsr_usz i = 0;
    while (flag[0] != 1 && i++ < 16777216) {}
    i = 0;
    while (i++ < 4194304) {}
    flag[0] = 2;
}
"#;

    fn gate_function(device: &DeviceCuda, name: &str) -> Result<Arc<CudaFunction>> {
        let src = assemble_source(&[], GATE_BODY);
        let key = make_key(device.ordinal_obj(), name, &src, &[])?;
        device.ordinal_obj().kernel_function(&key)
    }

    fn enqueue_gate(device: &DeviceCuda, flag: &CudaBuffer<i32>, spins: usize) -> Result<()> {
        let f = gate_function(device, "rstsr_test_gate")?;
        FlatLaunch::new(device.stream(), &f, 0)
            .explicit_shape((1, 1, 1), (1, 1, 1))
            .arg_buf(flag)
            .arg_u64(spins as u64)
            .launch()
    }

    fn release_gate(device: &DeviceCuda, flag: &CudaBuffer<i32>) -> Result<()> {
        let f = gate_function(device, "rstsr_test_release")?;
        FlatLaunch::new(device.stream(), &f, 0).explicit_shape((1, 1, 1), (1, 1, 1)).arg_buf(flag).launch()
    }

    #[test]
    fn foreign_stream_guards_smoke() {
        if !crate::registry::is_available() {
            return;
        }
        let n = 32usize;
        let mut w_values = vec![Complex::new(0.0f64, 0.0); n];
        let mut vr_values = vec![0.0f64; n * n];
        w_values[0] = Complex::new(0.0, 1.0);
        w_values[1] = Complex::new(0.0, -1.0);
        vr_values[0] = 1.0;
        vr_values[n] = 2.0;
        for j in 2..n {
            w_values[j] = Complex::new(j as f64, 0.0);
            vr_values[j * n + j] = 1.0;
        }
        // Each iteration places pending work on exactly one foreign buffer.
        // The bounded gate is released by an independent stream before the
        // final read; no host sleep, device sync, or global sync is used.
        // Smoke only: removing any one event guard still passed on the probed
        // runtime, so this exercises the routes without proving guard timing.
        for case in 0..5 {
            for _ in 0..4 {
                let exec_dev = DeviceCuda::new_stream_with_ordinal(0);
                let alloc_dev = DeviceCuda::new_stream_with_ordinal(0);
                assert_ne!(exec_dev.stream().inner().cu_stream(), alloc_dev.stream().inner().cu_stream());
                let control = alloc_dev.new_stream();
                let flag = CudaBuffer::<i32>::new_f(alloc_dev.stream(), 1).rstsr_unwrap();
                crate::transfer::upload_scalar(&flag, 0, &0).rstsr_unwrap();
                let exec_w = case != 0;
                let exec_vr = case != 1;
                let exec_info = case != 2;
                let exec_v = case < 3;
                let w_dev = if exec_w { &exec_dev } else { &alloc_dev };
                let vr_dev = if exec_vr { &exec_dev } else { &alloc_dev };
                let info_dev = if exec_info { &exec_dev } else { &alloc_dev };
                let v_dev = if exec_v { &exec_dev } else { &alloc_dev };
                let initial_w = if exec_w { w_values.clone() } else { vec![Complex::new(-7.0, 0.0); n] };
                let initial_vr = if exec_vr { vr_values.clone() } else { vec![0.0; n * n] };
                let mut w = rt::asarray((initial_w, [n].c(), w_dev)).into_dim::<Ix1>();
                let mut vr = rt::asarray((initial_vr, [n, n].c(), vr_dev)).into_dim::<Ix2>();
                let info = InfoSlot::new_f(info_dev.stream(), "Lapack TEST", InfoRule::AnyNonzero).rstsr_unwrap();
                let mut v = rt::asarray((vec![Complex::new(-7.0f64, 0.0); n * n], [n, n].c(), v_dev)).into_dim::<Ix2>();
                if case == 4 {
                    enqueue_gate(&exec_dev, &flag, 1 << 28).rstsr_unwrap();
                } else {
                    enqueue_gate(&alloc_dev, &flag, 1 << 28).rstsr_unwrap();
                }
                if !exec_w {
                    let source = rt::asarray((w_values.clone(), [n].c(), &exec_dev)).into_dim::<Ix1>();
                    let zero: Tensor<Complex<f64>, DeviceCuda, Ix1> = rt::zeros(([n].c(), &alloc_dev)).into_dim();
                    w = rt::add(&source, &zero);
                }
                if !exec_vr {
                    let source = rt::asarray((vr_values.clone(), [n, n].c(), &exec_dev)).into_dim::<Ix2>();
                    let zero: Tensor<f64, DeviceCuda, Ix2> = rt::zeros(([n, n].c(), &alloc_dev)).into_dim();
                    vr = rt::add(&source, &zero);
                }
                if !exec_info {
                    crate::transfer::upload_scalar(info.buf(), 0, &2).rstsr_unwrap();
                    crate::transfer::upload_scalar(info.buf(), 0, &0).rstsr_unwrap();
                }
                if !exec_v {
                    let replacement =
                        rt::asarray((vec![Complex::new(-9.0f64, 0.0); n * n], [n, n].c(), &exec_dev)).into_dim::<Ix2>();
                    let zero: Tensor<Complex<f64>, DeviceCuda, Ix2> = rt::zeros(([n, n].c(), &alloc_dev)).into_dim();
                    v = rt::add(&replacement, &zero);
                }
                let marker = CudaEvent::new_f(&exec_dev).rstsr_unwrap();
                marker.record(exec_dev.stream());
                marker.wait(control.stream());
                release_gate(&control, &flag).rstsr_unwrap();
                postprocess(&exec_dev, &info, w.raw(), Some(vr.raw()), Some(v.view_mut()), n, n).rstsr_unwrap();
                let v = crate::transfer::d2h_full(v.raw()).rstsr_unwrap();
                assert_eq!(v[0], Complex::new(1.0, 2.0), "case {case}");
                assert_eq!(v[1], Complex::new(1.0, -2.0), "case {case}");
                assert_eq!(v[n + 1], Complex::new(0.0, 0.0), "case {case}");
                assert_eq!(v[2 * n + 2], Complex::new(1.0, 0.0), "case {case}");
            }
        }
    }

    #[test]
    fn pair_expansion_and_writeback_are_info_guarded() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::default();
        let vr =
            crate::transfer::h2d_full(&device, vec![1.0f64, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).rstsr_unwrap();
        let w = crate::transfer::h2d_full(&device, vec![
            Complex::new(0.0f64, 4.0),
            Complex::new(0.0, -4.0),
            Complex::new(10.0, 0.0),
        ])
        .rstsr_unwrap();
        let mut v = rt::asarray((vec![Complex::new(-7.0f64, 0.0); 9], [3, 3].c(), &device)).into_dim::<Ix2>();
        let mut info = InfoSlot::new_f(device.stream(), "Lapack TEST", InfoRule::AnyNonzero).rstsr_unwrap();
        crate::transfer::h2d_scalar(info.buf_mut(), 0, 2);
        assert_eq!(crate::transfer::d2h_full(info.buf()).rstsr_unwrap(), vec![2]);
        postprocess(&device, &info, &w, Some(&vr), Some(v.view_mut()), 3, 3).rstsr_unwrap();
        let blocked = crate::transfer::d2h_full(v.raw()).rstsr_unwrap();
        assert!(blocked.iter().all(|&z| z == Complex::new(-7.0, 0.0)), "{blocked:?}");
        crate::transfer::memset_zero(info.buf_mut()).rstsr_unwrap();
        postprocess(&device, &info, &w, Some(&vr), Some(v.view_mut()), 3, 3).rstsr_unwrap();
        let w = crate::transfer::d2h_full(&w).rstsr_unwrap();
        assert_eq!(w, vec![Complex::new(0.0, 4.0), Complex::new(0.0, -4.0), Complex::new(10.0, 0.0)]);
        let v = crate::transfer::d2h_full(v.raw()).rstsr_unwrap();
        assert_eq!(&v[..2], &[Complex::new(1.0, -1.0), Complex::new(1.0, 1.0)]);
        assert_eq!(&v[2..4], &[Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)]);
        assert_eq!(&v[6..], &[Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(1.0, 0.0)]);
    }

    #[test]
    fn unpaired_imaginary_columns_remain_real() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::default();
        let vr = crate::transfer::h2d_full(&device, vec![1.0f64, 2.0, 3.0, 4.0, 99.0, 99.0]).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack TEST", InfoRule::AnyNonzero).rstsr_unwrap();
        let mut v = rt::asarray((vec![Complex::new(-7.0f64, 0.0); 4], [2, 2].c(), &device)).into_dim::<Ix2>();
        for w_values in
            [[Complex::new(10.0f64, 0.0), Complex::new(0.0, 4.0)], [Complex::new(0.0, -4.0), Complex::new(10.0, 0.0)]]
        {
            let w = crate::transfer::h2d_full(&device, w_values.to_vec()).rstsr_unwrap();
            postprocess(&device, &info, &w, Some(&vr), Some(v.view_mut()), 2, 2).rstsr_unwrap();
            assert_eq!(crate::transfer::d2h_full(v.raw()).rstsr_unwrap(), vec![
                Complex::new(1.0, 0.0),
                Complex::new(3.0, 0.0),
                Complex::new(2.0, 0.0),
                Complex::new(4.0, 0.0)
            ]);
        }
    }
}
