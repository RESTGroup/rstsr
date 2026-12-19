//! Listings for "Choosing and Configuring a Device".
//!
//! CPU-only: the serial and Faer devices of `rstsr-core`, plus one OpenBLAS
//! device value. No GPU device is constructed here.

use rstsr::prelude::*;

#[test]
fn example_device_type_and_value() {
    // ANCHOR: device_type_and_value
    // A device *type* is a Rust type; a device *value* is one configured
    // instance of that type.
    let serial = DeviceCpuSerial::default();
    let faer = DeviceFaer::new(2);

    // The type decides which backend computes and stores the data ...
    let a: Tensor<f64, DeviceCpuSerial> = rt::arange((6.0, &serial)).into_shape([2, 3]);
    let b: Tensor<f64, DeviceFaer> = rt::arange((6.0, &faer)).into_shape([2, 3]);
    // ... the value decides how that backend is configured.

    // The same value can be reused for many tensors.
    let c: Tensor<f64, DeviceFaer> = rt::zeros(([2, 3], &faer));

    assert_eq!(a.shape(), &[2, 3]);
    assert_eq!(b.shape(), &[2, 3]);
    assert_eq!(a[[1, 2]], 5.0);
    assert_eq!(b[[1, 2]], 5.0);
    assert_eq!(c.shape(), &[2, 3]);
    assert_eq!(c[[0, 0]], 0.0);

    println!("{}", a);
    // output:
    // [[ 0 1 2]
    //  [ 3 4 5]]
    println!("{}", b);
    // output:
    // [[ 0 1 2]
    //  [ 3 4 5]]
    // ANCHOR_END: device_type_and_value
}

#[test]
fn example_default_order() {
    // ANCHOR: default_order
    // The default order is part of the device value, not of the tensor.
    let mut device = DeviceCpuSerial::default();
    let initial_order = device.default_order();
    assert_eq!(initial_order, FlagOrder::C);

    device.set_default_order(RowMajor);
    let c = rt::arange((6.0, &device)).into_shape([2, 3]);

    device.set_default_order(ColMajor);
    let f = rt::arange((6.0, &device)).into_shape([2, 3]);

    // An explicit order wins over the device default order.
    let pinned: Tensor<f64, DeviceCpuSerial> = rt::zeros(([2, 3], RowMajor, &device));

    // Same flat sequence, different memory arrangement and different values
    // at the same logical index.
    assert_eq!(c.stride(), &[3, 1]);
    assert_eq!(f.stride(), &[1, 2]);
    assert_eq!(c[[0, 1]], 1.0);
    assert_eq!(f[[0, 1]], 2.0);
    assert_eq!(pinned.stride(), &[3, 1]);

    println!("{:?}", initial_order);
    // output: C
    println!("{:?}", c.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:?}", f.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    // ANCHOR_END: default_order
}

#[test]
fn example_same_device() {
    // ANCHOR: same_device
    let row = DeviceCpuSerial::default();
    let mut col = DeviceCpuSerial::default();
    col.set_default_order(ColMajor);

    // Two distinct values with the same configuration are the same device.
    assert!(row.same_device(&DeviceCpuSerial::default()));
    // The default order is part of the device identity.
    assert!(!row.same_device(&col));

    // Faer and the CPU BLAS devices also compare their thread count.
    let faer_1 = DeviceFaer::new(1);
    let faer_2 = DeviceFaer::new(2);
    assert!(!faer_1.same_device(&faer_2));
    assert!(faer_1.same_device(&DeviceFaer::new(1)));
    // ANCHOR_END: same_device
}

#[test]
fn example_same_device_not_copy() {
    // ANCHOR: same_device_not_copy
    let row = DeviceCpuSerial::default();
    let mut col = DeviceCpuSerial::default();
    col.set_default_order(ColMajor);
    assert!(!row.same_device(&col));

    // (1) Not the same device by `same_device`, yet no element is copied:
    //     the CPU device pair re-homes the same buffer.
    let a = rt::arange((12.0, &row)).into_shape([3, 4]);
    let ptr_a = a.as_ptr();
    let a = a.change_device(&col);
    assert_eq!(ptr_a, a.as_ptr());
    assert_eq!(a.shape(), &[3, 4]);
    assert_eq!(a[[2, 3]], 11.0);

    // (2) The same device by `same_device`, yet `into_device` copies, because
    //     the layout of the input does not cover the whole storage.
    let base = rt::arange((12.0, &row)).into_shape([3, 4]);
    let part = base.slice((.., 0..2));
    let part = part.into_device(&row);
    assert_ne!(base.as_ptr(), part.as_ptr());
    assert_eq!(part.shape(), &[3, 2]);
    assert_eq!(part[[2, 1]], 9.0);
    // ANCHOR_END: same_device_not_copy
}

#[test]
fn example_blas_device_value() {
    // ANCHOR: blas_device_value
    // An enabled CPU BLAS backend is re-exported by `rstsr::prelude`.
    let device = DeviceOpenBLAS::new(2);
    let a = rt::arange((6.0, &device)).into_shape([2, 3]);

    assert_eq!(a.shape(), &[2, 3]);
    assert_eq!(a.stride(), &[3, 1]);
    assert_eq!(a[[1, 0]], 3.0);

    // The thread count is part of the device identity, as for Faer.
    assert!(!device.same_device(&DeviceOpenBLAS::new(4)));
    assert!(device.same_device(&DeviceOpenBLAS::new(2)));

    println!("{:?}", a.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    // ANCHOR_END: blas_device_value
}
