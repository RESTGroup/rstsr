//! Device postprocessing of real GEEV outputs: complex eigenvalues and the
//! LAPACK conjugate-pair representation of real right eigenvectors.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernel::{assemble_source, make_key, order_input, order_output, FlatLaunch};
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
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
    if (w[j].im > 0) {
        z = @OUT@(re, vr[i + ldvr * (j + 1)]);
    } else if (w[j].im < 0) {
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
/// device. The write is guarded by the library's `info`; absent vector output
/// needs no launch.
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
    let exec = device.stream();
    // Input guards cover the enqueue; publish the write to the allocation stream.
    let _info = order_input(info.buf(), exec)?;
    let _w = order_input(w, exec)?;
    let _vr = vr.map(|buf| order_input(buf, exec)).transpose()?;
    let strides = *v.layout().stride();
    launch(device, info, w, vr, Some(v.as_mut_ptr()), n, ldvr, strides[0], strides[1])?;
    let _publish = order_output(v.raw(), exec)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::info::InfoRule;
    use rstsr::prelude::*;
    use rstsr_core::prelude_dev::DataCow;

    #[test]
    fn foreign_stream_inputs_and_output_are_ordered() {
        if !crate::registry::is_available() {
            return;
        }
        let exec_dev = DeviceCuda::new_stream_with_ordinal(0);
        let alloc_dev = DeviceCuda::new_stream_with_ordinal(0);
        assert_ne!(exec_dev.stream().inner().cu_stream(), alloc_dev.stream().inner().cu_stream());
        let n = 64usize;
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
        let w_src = rt::asarray((w_values, [n].c(), &alloc_dev)).into_dim::<Ix1>();
        let vr_src = rt::asarray((vr_values, [n, n].c(), &alloc_dev)).into_dim::<Ix2>();
        let zero_c: Tensor<Complex<f64>, DeviceCuda, Ix1> = rt::zeros(([n].c(), &alloc_dev)).into_dim();
        let zero_r: Tensor<f64, DeviceCuda, Ix1> = rt::zeros(([n].c(), &alloc_dev)).into_dim();
        let info = InfoSlot::new_f(alloc_dev.stream(), "Lapack TEST", InfoRule::AnyNonzero).rstsr_unwrap();
        // Compile the postprocess kernel before the ordering-critical section.
        let mut warm = rt::asarray((vec![Complex::new(-7.0f64, 0.0)], [1, 1].c(), &alloc_dev)).into_dim::<Ix2>();
        postprocess(&exec_dev, &info, w_src.raw(), Some(vr_src.raw()), Some(warm.view_mut()), 0, 0).rstsr_unwrap();
        let v = rt::asarray((vec![Complex::new(-7.0f64, 0.0); n * n], [n, n].c(), &alloc_dev)).into_dim::<Ix2>();
        let (storage, layout) = v.into_cow().into_raw_parts();
        let (data, _) = storage.into_raw_parts();
        let DataCow::Owned(data) = data else { unreachable!("owned output") };
        // SAFETY: the buffer has n*n elements and the layout is contiguous n x n;
        // its allocation stream intentionally differs from the tensor device.
        let mut v: Tensor<Complex<f64>, DeviceCuda, Ix2> =
            unsafe { TensorBase::new_unchecked(Storage::new(data, exec_dev.clone()), layout) };
        // Keep the allocation stream busy before its device-side writes: without
        // input guards the execution-stream kernel would read the old contents.
        let delay = rt::arange((0.0f64, (1 << 20) as f64, 1.0, &alloc_dev));
        let mut delay = rt::sin(&delay);
        for _ in 0..127 {
            delay = rt::sin(&delay);
        }
        let _delay = delay;
        let exec_delay = rt::arange((0.0f64, (1 << 20) as f64, 1.0, &exec_dev));
        let exec_delay = rt::sin(&exec_delay);
        let _exec_delay = rt::sin(&exec_delay);
        let w = rt::add(&w_src, &zero_c);
        let vr = rt::add(&vr_src, &zero_r);
        postprocess(&exec_dev, &info, w.raw(), Some(vr.raw()), Some(v.view_mut()), n, n).rstsr_unwrap();
        // This read synchronizes only the allocation stream, so it also proves
        // that the execution-stream write was published back to that stream.
        let v = crate::transfer::d2h_full(v.raw()).rstsr_unwrap();
        assert_eq!(v[0], Complex::new(1.0, 2.0));
        assert_eq!(v[1], Complex::new(1.0, -2.0));
        assert_eq!(v[n + 1], Complex::new(0.0, 0.0));
        assert_eq!(v[2 * n + 2], Complex::new(1.0, 0.0));
        assert_eq!(v[(n - 1) * n + n - 1], Complex::new(1.0, 0.0));
        alloc_dev.synchronize();
        exec_dev.synchronize();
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
}
