//! Public kernel facade: this integration test compiles as an external crate,
//! so it can only use the public API. Load a naive kernel through
//! `make_key`/`kernel_function` and launch it with the re-exported `cudarc`.

use rstsr_cuda::cudarc::driver::{LaunchConfig, PushKernelArg};
use rstsr_cuda::device::DeviceCuda;
use rstsr_cuda::kernel;

#[test]
fn public_kernel_api_loads_and_launches_naive_kernel() {
    require_device!();

    let dev = DeviceCuda::new(0);
    let src = r#"
extern "C" __global__ void ext_scale_add(float* y, const float* x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + 1.0f;
    }
}
"#;
    let key = kernel::make_key(dev.ordinal_obj(), "ext_scale_add", src, &[]).unwrap();
    assert_eq!(key.name, "ext_scale_add");
    let target = key.arch.as_str();
    assert!(target.starts_with("sm_") || target.starts_with("compute_"), "unexpected target {target}");
    let function = dev.ordinal_obj().kernel_function(&key).unwrap();

    let stream = dev.stream().inner().clone();
    let x = stream.clone_htod(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let mut y = stream.clone_htod(&[0.0f32; 4]).unwrap();
    let a = 2.5f32;
    let n = 4i32;

    // SAFETY: arguments match the kernel signature; `x` and `y` outlive the
    // enqueue, and the stream is synchronized before `y` is read back.
    unsafe {
        stream
            .launch_builder(&function)
            .arg(&mut y)
            .arg(&x)
            .arg(&a)
            .arg(&n)
            .launch(LaunchConfig::for_num_elems(n as u32))
            .unwrap();
    }
    stream.synchronize().unwrap();

    let host = stream.clone_dtoh(&y).unwrap();
    assert_eq!(host, vec![3.5, 6.0, 8.5, 11.0]);
}
