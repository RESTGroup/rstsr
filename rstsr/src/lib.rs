#![doc = include_str!("../notes_to_api_doc.md")]
#![doc = include_str!("../readme.md")]
// the crate-root table of contents links the `cheatsheet::linalg` subpage,
// which does not exist without the `linalg` feature
#![cfg_attr(not(feature = "linalg"), allow(rustdoc::broken_intra_doc_links))]
#![cfg_attr(not(test), no_std)]
// documents which items require an optional feature (docs.rs renders the badges)
#![cfg_attr(docsrs, feature(doc_cfg))]
pub mod prelude;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;

// re-exported so the crate-level doc pages can link `crate::order_semantics`
pub use rstsr_core::order_semantics;

#[allow(unused_imports)]
use crate as rstsr;

pub mod cheatsheet {
    #![doc = include_str!("docs/cheatsheet.md")]
    #![allow(unused_imports)]
    // the core page links to the linalg subpage, which is absent without `linalg`
    #![cfg_attr(not(feature = "linalg"), allow(rustdoc::broken_intra_doc_links))]

    use crate::prelude::*;
    use rt::*;

    #[cfg(feature = "linalg")]
    pub mod linalg {
        #![doc = include_str!("docs/cheatsheet_linalg.md")]
        #![allow(unused_imports)]

        use crate::prelude::*;
        use rt::linalg::*;
        use rt::*;
    }
}

pub mod api_specification {
    #![doc = include_str!("docs/api_specification.md")]
    #![allow(unused_imports)]

    use crate::prelude::*;
    use rstsr_dtype_traits::*;
    use rt::*;
    extern crate alloc;
    use rstsr_dtype_traits::*;
}

pub mod array_api_standard {
    #![doc = include_str!("docs/array_api_standard.md")]
    #![doc = include_str!("docs/array_api_standard_extension.md")]
    #![allow(unused_imports)]

    use crate::prelude::*;
    use core::ops::*;
    use num::complex::ComplexFloat;
    use num::{pow::Pow, Complex, Float, Integer, Num, Signed};
    use rstsr_core::prelude_dev::Indexer;
    use rstsr_dtype_traits::*;
    use rt::*;
}

#[test]
fn test() {
    use crate::prelude::*;

    // 3x2 matrix with c-contiguous memory layout
    let a = rt::asarray((vec![6., 2., 7., 4., 8., 5.], [3, 2].c()));

    // 2x4x3 matrix by arange and reshaping
    let b = rt::arange(24.);
    let b = b.reshape((-1, 4, 3));
    // in one line, you can also
    // let b = rt::arange(24.).into_shape((-1, 4, 3));

    // broadcasted matrix multiplication
    let c = b % a;

    // print layout of the result
    println!("{:?}", c.layout());
    // output:
    // 3-Dim (dyn), contiguous: Cc
    // shape: [2, 4, 2], stride: [8, 2, 1], offset: 0

    // print the result
    println!("{c:6.1}");
    // output:
    // [[[   23.0   14.0]
    //   [   86.0   47.0]
    //   [  149.0   80.0]
    //   [  212.0  113.0]]
    //
    //  [[  275.0  146.0]
    //   [  338.0  179.0]
    //   [  401.0  212.0]
    //   [  464.0  245.0]]]
}

#[cfg(feature = "dlpack")]
#[test]
fn test_dlpack_prelude() {
    use crate::prelude::*;

    // the bridge crate is surfaced through the prelude namespace `rt::dlpack`
    let device = DeviceCpuSerial::default();
    let tensor: Tensor<f64, DeviceCpuSerial, IxD> = rt::arange_f((0.0, 5.0, 1.0, &device)).unwrap();
    let shared = rt::dlpack::into_shared_dlpack_f(tensor).unwrap();
    let export: dlpack::DlpackExport = rt::dlpack::to_dlpack_shared(&shared);
    assert_eq!(export.flags(), rstsr_cpu_dlpack::dlpark::DlpackFlags::READ_ONLY.bits());

    // a second function of the namespace, pinned by signature
    let _: fn(Tensor<f64, DeviceCpuSerial, IxD>) -> rt::dlpack::DlpackExport = rt::dlpack::into_dlpack;
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_prelude() {
    use crate::prelude::*;

    // the cuTENSOR wrapper module is reachable through both facade paths; the accessor is
    // fallible and never panics, so this needs no GPU and no loadable libcutensor
    #[cfg(feature = "cutensor")]
    {
        let _ = rt::cuda::cutensor_wrap::compute_desc::desc_32f();
        let _ = cuda::cutensor_wrap::compute_desc::desc_64f();
        // the einsum/tensordot entries surface as `rt::cuda::*`; they are generic over
        // `impl Trait` operand lists, so their path check is the real call below (GPU branch)
        let _: fn(&rt::cuda::DeviceCuda) = rt::cuda::synchronize;
    }

    // the CUDA backend is surfaced through the prelude namespace `rt::cuda`
    if !rt::cuda::is_available() {
        println!("skipping: no CUDA device visible");
        return;
    }

    let device_cpu = DeviceCpuSerial::default();
    let device = rt::cuda::device_f(0).unwrap();

    // default-feature path: DeviceFaer must be able to hand a tensor to DeviceCuda and back
    #[cfg(feature = "faer")]
    {
        let faer = DeviceFaer::default();
        let a_faer = rt::arange_f((0.0, 4.0, 1.0, &faer)).unwrap();
        let on_cuda: Tensor<f64, rt::cuda::DeviceCuda, IxD> = a_faer.to_device_f(&device).unwrap();
        let _: Tensor<f64, DeviceFaer, IxD> = on_cuda.to_device_f(&faer).unwrap();
    }

    let a: Tensor<f64, rt::cuda::DeviceCuda, IxD> = rt::arange_f((0.0, 5.0, 1.0, &device)).unwrap();
    let b = rt::sin_f(&a).unwrap();
    rt::cuda::synchronize(&device);
    let host = b.to_device_f(&device_cpu).unwrap();
    let expected = rt::sin_f(rt::arange_f((0.0, 5.0, 1.0, &device_cpu)).unwrap()).unwrap();
    // GPU transcendentals differ from libm in the last ulp; compare with a tolerance
    assert!(rt::allclose_f(&expected, &host, None).unwrap());

    // the einsum/tensordot entries, called through the facade namespace (a 2x2
    // contraction with exact integer values; `[]` is a host-storage impl, so read back).
    // `einsum_f` declines with UnImplemented when libcutensor is not loadable; that is a skip,
    // not a test failure.
    let ea = rt::arange_f((0.0, 4.0, 1.0, &device)).unwrap().into_shape([2, 2]).into_dim::<IxD>();
    let eb = rt::arange_f((4.0, 8.0, 1.0, &device)).unwrap().into_shape([2, 2]).into_dim::<IxD>();
    let einsum = match rt::cuda::einsum_f("ij,jk->ik", (&ea, &eb), true, None) {
        Ok(got) => Some(got.to_device_f(&device_cpu).unwrap()),
        Err(err) if matches!(&err.inner, rstsr_core::prelude_dev::RSTSRError::UnImplemented(_)) => {
            println!("skipping CUDA einsum: libcutensor is not available");
            None
        },
        Err(err) => panic!("CUDA einsum failed: {err:?}"),
    };
    if let Some(got) = einsum {
        assert_eq!(got[[0, 0]], 6.0);
        assert_eq!(got[[0, 1]], 7.0);
        assert_eq!(got[[1, 0]], 26.0);
        assert_eq!(got[[1, 1]], 31.0);
        let got = rt::cuda::tensordot(ea.view(), eb.view(), 1).to_device_f(&device_cpu).unwrap();
        assert_eq!(got[[1, 1]], 31.0);
    }

    // a second function of the namespace, pinned by signature
    let _: fn(&rt::cuda::DeviceCuda) = rt::cuda::synchronize;

    // the top-level alias module `rstsr::cuda` carries the same prelude
    let _: fn(&crate::cuda::prelude::DeviceCuda) = rt::cuda::synchronize;
}

#[cfg(feature = "hip")]
#[test]
fn test_hip_prelude() {
    use crate::prelude::*;

    // the hipTensor wrapper module is reachable through both facade paths; the accessor is
    // fallible and never panics, so this needs no GPU and no loadable libhiptensor
    #[cfg(feature = "hiptensor")]
    {
        let _ = rt::hip::cutensor_wrap::compute_desc::desc_32f();
        let _ = hip::cutensor_wrap::compute_desc::desc_64f();
        let _: fn(&rt::hip::DeviceHip) = rt::hip::synchronize;
    }

    // the HIP backend is surfaced through the prelude namespace `rt::hip`
    if !rt::hip::is_available() {
        println!("skipping: no HIP device visible");
        return;
    }

    let device_cpu = DeviceCpuSerial::default();
    let device = rt::hip::device_f(0).unwrap();

    // default-feature path: DeviceFaer must be able to hand a tensor to DeviceHip and back
    #[cfg(feature = "faer")]
    {
        let faer = DeviceFaer::default();
        let a_faer = rt::arange_f((0.0, 4.0, 1.0, &faer)).unwrap();
        let on_hip: Tensor<f64, rt::hip::DeviceHip, IxD> = a_faer.to_device_f(&device).unwrap();
        let _: Tensor<f64, DeviceFaer, IxD> = on_hip.to_device_f(&faer).unwrap();
    }

    let a: Tensor<f64, rt::hip::DeviceHip, IxD> = rt::arange_f((0.0, 5.0, 1.0, &device)).unwrap();
    let b = rt::sin_f(&a).unwrap();
    rt::hip::synchronize(&device);
    let host = b.to_device_f(&device_cpu).unwrap();
    let expected = rt::sin_f(rt::arange_f((0.0, 5.0, 1.0, &device_cpu)).unwrap()).unwrap();
    // GPU transcendentals differ from libm in the last ulp; compare with a tolerance
    assert!(rt::allclose_f(&expected, &host, None).unwrap());

    // the canonical HIP alias module `rstsr::hip` carries the same prelude
    let _: fn(&crate::hip::prelude::DeviceHip) = rt::hip::synchronize;
}
