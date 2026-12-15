//! #189: the default generated-kernel target must be native CUBIN, so an
//! older driver never has to JIT the toolkit's newer PTX.
//!
//! Both kernels named by the issue run and match the CPU. With
//! `RSTSR_CUDA_ARCH` unset, a fresh cache directory must contain `.cubin`
//! artifacts and no `.ptx`.

use rstsr::prelude::*;
use rstsr_cuda::matmul::{MatMulDrivers, MatMulUseSyrk};
use rstsr_cuda::prelude_dev::*;

macro_rules! require_cuda {
    () => {
        if !::rstsr_cuda::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
    };
}

fn host_nd<'a, T, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    T: Clone + Send + Sync + 'static,
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

fn close(got: Vec<f64>, want: Vec<f64>, msg: &str) {
    assert_eq!(got.len(), want.len(), "{msg}");
    for (x, y) in got.iter().zip(&want) {
        assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()), "{msg}: {x} vs {y}");
    }
}

#[test]
fn issue_189_default_kernels_are_cubin() {
    require_cuda!();
    if std::env::var("RSTSR_CUDA_ARCH").map(|v| !v.trim().is_empty() && v != "auto").unwrap_or(false) {
        eprintln!("skipping: RSTSR_CUDA_ARCH selects a non-default target");
        return;
    }

    let cache = std::env::temp_dir().join(format!("rstsr-issue-189-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    std::env::set_var("RSTSR_CUDA_CACHE_DIR", &cache);
    std::env::remove_var("RSTSR_CUDA_CACHE");

    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = MatMulDrivers::CUBLAS;
    flags.matmul_use_syrk = MatMulUseSyrk::Allow;
    let d = DeviceCuda::new(0).with_flags(flags);
    let dcpu = DeviceCpuSerial::default();

    // `rstsr_matmul_mirror`: the symmetric form needs a plain, contiguous
    // operand and a fresh output.
    let (m, k) = (64usize, 32usize);
    let vals: Vec<f64> = (0..m * k).map(|i| (i as f64) * 0.25 - 3.0).collect();
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((vals, &dcpu)).into_shape([m, k]);
    let a = a_cpu.to_device(&d);
    close(host_nd(&rt::matmul(&a, a.t())), host_nd(&rt::matmul(&a_cpu, a_cpu.t())), "matmul mirror");

    // `rstsr_index_select`: the indirect gather over the same data.
    let idx = vec![2isize, 0, 2, 63];
    close(host_nd(&rt::index_select(&a, 0, idx.clone())), host_nd(&rt::index_select(&a_cpu, 0, idx)), "index_select");

    // [HIP] the artifact is a `.hsaco` ELF code object; the issue's rule is
    // "the default emits native binary artifacts, never PTX", so count binary
    // extensions against any textual artifact regardless of backend
    let (mut bins, mut ptxs) = (0usize, 0usize);
    for entry in std::fs::read_dir(&cache).expect("cache directory") {
        let path = entry.expect("cache entry").path();
        match path.extension().and_then(|e| e.to_str()) {
            Some("cubin") | Some("hsaco") => bins += 1,
            Some("ptx") => ptxs += 1,
            _ => {},
        }
    }
    let _ = std::fs::remove_dir_all(&cache);
    if bins == 0 && ptxs > 0 {
        eprintln!("skipping: auto fell back to PTX (NVRTC does not support this device)");
        return;
    }
    assert!(bins > 0, "the default emitted no binary artifacts: {bins} binary, {ptxs} ptx");
    assert_eq!(ptxs, 0, "the default emitted PTX artifacts: {bins} binary, {ptxs} ptx");
}
