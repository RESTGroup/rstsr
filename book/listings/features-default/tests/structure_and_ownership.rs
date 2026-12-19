use rstsr_core::prelude::*;

#[test]
fn example_tensor_ownership() {
    // ANCHOR: tensor_ownership
    // generate 1-D owned tensor
    let tensor = rt::arange(12);
    let ptr_1 = tensor.as_ptr();

    // this will give owned tensor with 2-D shape
    // since previous tensor is contiguous, this will not copy memory
    let mut tensor = tensor.into_shape([3, 4]);
    tensor += 1; // inplace operation
    let ptr_2 = tensor.as_ptr();

    // until now, memory has not been copied
    assert_eq!(ptr_1, ptr_2);

    // convert to view
    let tensor_view = tensor.view();

    // from view to owned tensor
    let tensor = tensor_view.into_owned();
    let ptr_3 = tensor.as_ptr();

    // now memory has been copied
    assert_ne!(ptr_2, ptr_3);
    // ANCHOR_END: tensor_ownership
}

#[test]
fn example_to_vec() {
    // ANCHOR: to_vec
    // generate *dynamic* 2-D tensor (vec![3, 4] is dynamic)
    let a = rt::arange(12.0).into_shape(vec![3, 4]);
    let b = rt::arange(4.0);

    // matrix multiplication (gemv 2-D x 1-D case)
    let c = a % b;
    println!("{:?}", c);
    let ptr_1 = c.as_ptr();

    // convert to Vec<f64>
    let c = c.into_vec();
    let ptr_2 = c.as_ptr();

    println!("{:?}", c);
    println!("{:?}", core::any::type_name_of_val(&c));
    assert_eq!(c, vec![14.0, 38.0, 62.0]);

    // memory has been moved and no copy occurs if using `into_vec` instead of `to_vec`
    assert_eq!(ptr_1, ptr_2);
    // ANCHOR_END: to_vec

    // ANCHOR: as_ptr_additional
    let a = rt::arange(12.0).into_shape([3, 4]);
    let a_ptr = a.as_ptr();
    println!("{:}", a);
    // output: [[ 0 1 2 3]
    //          [ 4 5 6 7]
    //          [ 8 9 10 11]]

    // please note that b is not contiguous
    // be careful if you want to use `as_ptr` on non-contiguous tensor
    let b = a.i(slice!(1, None, -1));
    let b_ptr = b.as_ptr();
    println!("{:}", b);
    // output: [[ 4 5 6 7]
    //          [ 0 1 2 3]]

    println!("{:}", unsafe { a_ptr.offset_from(b_ptr) });
    // output: -4
    // ANCHOR_END: as_ptr_additional
}

#[test]
fn example_to_scalar() {
    // ANCHOR: to_scalar
    // a: [0, 1, 2, 3, 4]
    let a = rt::arange(5.0);

    // b: [4, 3, 2, 1, 0]
    let b = rt::arange(5.0);
    let b = b.slice(slice!(None, None, -1)); // or b.flip(0)

    // matrix multiplication (dot product for 1-D case)
    let c = a % b;

    // to now, it is still 0-D tensor
    println!("{:?}", c);

    // convert to scalar
    let c = c.to_scalar();
    println!("{:?}", c);
    assert_eq!(c, 10.0);
    // ANCHOR_END: to_scalar
}

#[test]
fn example_dim_conversion() {
    // ANCHOR: dim_conversion
    // fixed dimension
    let a = rt::arange(12).into_shape([3, 4]);
    println!("{:?}", a);
    // output: 2-Dim (dyn), contiguous: Cc

    // convert to dynamic dimension
    let a = a.into_dim::<IxD>(); // or a.into_dyn();
    println!("{:?}", a);
    // output: 2-Dim (dyn), contiguous: Cc

    // convert to fixed dimension again
    let a = a.into_dim::<Ix2>();
    println!("{:?}", a);
    // output: 2-Dim, contiguous: Cc
    // ANCHOR_END: dim_conversion

    // ANCHOR: dyn_dim_construct
    let a = rt::arange(12).into_shape(vec![3, 4]);
    println!("{:?}", a);
    // output: 2-Dim (dyn), contiguous: Cc
    // ANCHOR_END: dyn_dim_construct
}

#[test]
fn example_device_conv_01() {
    // ANCHOR: device_conv_01
    let mut device = DeviceFaer::new(2);
    device.set_default_order(RowMajor);
    let mut serial = DeviceCpuSerial::default();
    serial.set_default_order(RowMajor);

    // Extension methods take a `&device` argument; the source tensors were
    // created with the device value inside the argument tuple.
    let a = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_a = a.as_ptr();
    let view: TensorView<'_, f64, DeviceCpuSerial> = a.to_device(&serial);
    assert!(view.device().same_device(&serial));
    assert_eq!(view.as_ptr(), ptr_a);
    assert_eq!(view.stride(), &[3, 1]);
    assert_eq!(view[[1, 2]], 5.0);

    let b = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_b = b.as_ptr();
    let owned: Tensor<f64, DeviceCpuSerial> = b.into_device(&serial);
    assert!(owned.device().same_device(&serial));
    assert_eq!(owned.as_ptr(), ptr_b);
    assert_eq!(owned.stride(), &[3, 1]);
    assert_eq!(owned[[1, 2]], 5.0);

    let c = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_c = c.as_ptr();
    let changed: Tensor<f64, DeviceCpuSerial> = c.change_device(&serial);
    assert!(changed.device().same_device(&serial));
    assert_eq!(changed.as_ptr(), ptr_c);
    assert_eq!(changed.stride(), &[3, 1]);
    assert_eq!(changed[[1, 2]], 5.0);

    // The fallible forms return the same kinds inside `Result`.
    let d = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_d = d.as_ptr();
    let view_f: TensorView<'_, f64, DeviceCpuSerial> = d.to_device_f(&serial).unwrap();
    assert!(view_f.device().same_device(&serial));
    assert_eq!(view_f.as_ptr(), ptr_d);
    assert_eq!(view_f[[1, 2]], 5.0);

    let e = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_e = e.as_ptr();
    let owned_f: Tensor<f64, DeviceCpuSerial> = e.into_device_f(&serial).unwrap();
    assert!(owned_f.device().same_device(&serial));
    assert_eq!(owned_f.as_ptr(), ptr_e);
    assert_eq!(owned_f[[1, 2]], 5.0);

    let f = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_f = f.as_ptr();
    let changed_f: Tensor<f64, DeviceCpuSerial> = f.change_device_f(&serial).unwrap();
    assert!(changed_f.device().same_device(&serial));
    assert_eq!(changed_f.as_ptr(), ptr_f);
    assert_eq!(changed_f[[1, 2]], 5.0);

    println!("{:?}", changed.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:}", changed_f);
    // output:
    // [[ 0 1 2]
    //  [ 3 4 5]]
    // ANCHOR_END: device_conv_01
}

#[test]
fn example_device_conv_02() {
    // ANCHOR: device_conv_02
    let mut device = DeviceFaer::new(2);
    device.set_default_order(RowMajor);
    let mut serial = DeviceCpuSerial::default();
    serial.set_default_order(RowMajor);

    // (1) Full-storage owned tensor: `change_device` re-homes the buffer.
    let a = rt::arange((12.0, &device)).into_shape([3, 4]);
    let ptr_a = a.as_ptr();
    let rehomed: Tensor<f64, DeviceCpuSerial> = a.change_device(&serial);
    assert_eq!(rehomed.as_ptr(), ptr_a);
    assert_eq!(rehomed.stride(), &[4, 1]);
    assert_eq!(rehomed[[2, 3]], 11.0);

    // (2) Borrowing form: the result is a view of the same buffer.
    let b = rt::arange((12.0, &device)).into_shape([3, 4]);
    let ptr_b = b.as_ptr();
    let view: TensorView<'_, f64, DeviceCpuSerial> = b.to_device(&serial);
    assert_eq!(view.as_ptr(), ptr_b);
    assert_eq!(view.stride(), &[4, 1]);

    // (3) Consuming a view must produce an owned buffer; this slice does not
    // cover its storage, so the visible elements are gathered into a new buffer.
    let base = rt::arange((12.0, &device)).into_shape([3, 4]);
    let slice = base.slice((.., 0..2));
    assert_eq!(slice.stride(), &[4, 1]);
    let gathered: Tensor<f64, DeviceCpuSerial> = slice.into_device(&serial);
    assert_ne!(gathered.as_ptr(), base.as_ptr());
    assert_eq!(gathered.shape(), &[3, 2]);
    assert_eq!(gathered.stride(), &[2, 1]);
    assert_eq!(gathered[[2, 1]], 9.0);

    // (4) `change_device` on a view keeps both the buffer and the sliced layout.
    let base2 = rt::arange((12.0, &device)).into_shape([3, 4]);
    let slice2 = base2.slice((.., 0..2));
    let ptr_slice2 = slice2.as_ptr();
    let kept: TensorView<'_, f64, DeviceCpuSerial> = slice2.change_device(&serial);
    assert_eq!(kept.as_ptr(), ptr_slice2);
    assert_eq!(kept.stride(), &[4, 1]);
    assert_eq!(kept[[2, 1]], 9.0);

    // Whether a conversion copies depends on the device pair, the form and
    // the layout; these CPU pairs re-home an owned buffer.
    println!("{:?}", rehomed.as_ptr() == ptr_a);
    // output: true
    println!("{:?}", gathered.as_ptr() == base.as_ptr());
    // output: false
    println!("{:?}", kept.layout());
    // output:
    // 2-Dim (dyn), contiguous: c
    // shape: [3, 2], stride: [4, 1], offset: 0
    println!("{:?}", gathered.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [3, 2], stride: [2, 1], offset: 0
    // ANCHOR_END: device_conv_02
}

#[test]
fn example_device_conv_03() {
    // ANCHOR: device_conv_03
    // `same_device` compares device configuration: for Faer it is thread
    // count and default order; for the serial device it is the default order.
    let mut row = DeviceFaer::new(2);
    row.set_default_order(RowMajor);
    let mut col = DeviceFaer::new(2);
    col.set_default_order(ColMajor);
    let mut same_row = DeviceFaer::new(2);
    same_row.set_default_order(RowMajor);
    let mut more_threads = DeviceFaer::new(4);
    more_threads.set_default_order(RowMajor);
    assert!(!row.same_device(&col));
    assert!(row.same_device(&same_row));
    assert!(!row.same_device(&more_threads));

    let mut serial = DeviceCpuSerial::default();
    serial.set_default_order(RowMajor);
    let mut serial_col = DeviceCpuSerial::default();
    serial_col.set_default_order(ColMajor);
    assert!(!serial.same_device(&serial_col));

    // Not the same device, yet the CPU pair re-homes the owned buffer.
    let a = rt::arange((12.0, &row)).into_shape([3, 4]);
    let ptr_a = a.as_ptr();
    let rehomed: Tensor<f64, DeviceFaer> = a.change_device(&col);
    assert!(rehomed.device().same_device(&col));
    assert_eq!(rehomed.as_ptr(), ptr_a);
    assert_eq!(rehomed.stride(), &[4, 1]);

    // Same device value, yet `into_device` must own the result; this slice
    // does not cover its storage, so the visible elements are gathered.
    let base = rt::arange((12.0, &row)).into_shape([3, 4]);
    let part = base.slice((.., 0..2));
    let gathered: Tensor<f64, DeviceFaer> = part.into_device(&row);
    assert!(gathered.device().same_device(&row));
    assert_ne!(gathered.as_ptr(), base.as_ptr());
    assert_eq!(gathered.stride(), &[2, 1]);
    assert_eq!(gathered[[2, 1]], 9.0);

    println!("{:?}", row.same_device(&col));
    // output: false
    println!("{:?}", row.same_device(&same_row));
    // output: true
    println!("{:?}", serial.same_device(&serial_col));
    // output: false
    println!("{:?}", rehomed.as_ptr() == ptr_a);
    // output: true
    println!("{:?}", gathered.as_ptr() == base.as_ptr());
    // output: false
    println!("{:?}", gathered.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [3, 2], stride: [2, 1], offset: 0
    // ANCHOR_END: device_conv_03
}

#[test]
fn example_device_conv_04() {
    // ANCHOR: device_conv_04
    let mut device = DeviceFaer::new(2);
    device.set_default_order(RowMajor);
    let mut serial = DeviceCpuSerial::default();
    serial.set_default_order(ColMajor);
    assert_eq!(serial.default_order(), ColMajor);

    let base = rt::arange((12.0, &device)).into_shape([3, 4]);
    let part = base.slice((.., 0..2));
    assert_eq!(part.shape(), &[3, 2]);
    assert_eq!(part.stride(), &[4, 1]);

    // Borrowing conversion keeps dtype, shape, values and the exact layout.
    let view: TensorView<'_, f64, DeviceCpuSerial> = part.to_device(&serial);
    assert!(view.device().same_device(&serial));
    assert_eq!(view.shape(), &[3, 2]);
    assert_eq!(view.stride(), &[4, 1]);
    assert_eq!(view[[0, 1]], 1.0);
    assert_eq!(view[[2, 1]], 9.0);

    // `change_device` keeps the sliced layout for a tensor that owns its buffer.
    let owned_part = base.slice((.., 0..2)).into_owned_keep_layout();
    let ptr_owned = owned_part.as_ptr();
    let kept: Tensor<f64, DeviceCpuSerial> = owned_part.change_device(&serial);
    assert_eq!(kept.shape(), &[3, 2]);
    assert_eq!(kept.stride(), &[4, 1]);
    assert_eq!(kept.as_ptr(), ptr_owned);
    assert_eq!(kept[[2, 1]], 9.0);

    // `into_device` must own the result; this slice is gathered instead of
    // keeping its layout, and the target default order is not imposed.
    let gathered: Tensor<f64, DeviceCpuSerial> = base.slice((.., 0..2)).into_device(&serial);
    assert!(gathered.device().same_device(&serial));
    assert_eq!(gathered.shape(), &[3, 2]);
    assert_eq!(gathered.stride(), &[2, 1]);
    assert!(gathered.c_contig());
    assert!(!gathered.f_contig());
    assert_eq!(gathered[[0, 1]], 1.0);
    assert_eq!(gathered[[2, 1]], 9.0);
    assert_ne!(gathered.as_ptr(), base.as_ptr());
    assert_ne!(gathered.as_ptr(), part.as_ptr());

    println!("{:?}", view.layout());
    // output:
    // 2-Dim (dyn), contiguous: c
    // shape: [3, 2], stride: [4, 1], offset: 0
    println!("{:?}", kept.layout());
    // output:
    // 2-Dim (dyn), contiguous: c
    // shape: [3, 2], stride: [4, 1], offset: 0
    println!("{:?}", gathered.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [3, 2], stride: [2, 1], offset: 0
    println!("{:}", gathered);
    // output:
    // [[ 0 1]
    //  [ 4 5]
    //  [ 8 9]]
    // ANCHOR_END: device_conv_04
}

#[test]
fn example_device_conv_05() {
    // ANCHOR: device_conv_05
    let mut device = DeviceFaer::new(2);
    device.set_default_order(RowMajor);
    let mut serial = DeviceCpuSerial::default();
    serial.set_default_order(RowMajor);

    // Host `Vec` route: the borrowing form copies a 1-D tensor, the consuming
    // form moves a full 1-D buffer.
    let a = rt::arange((6.0, &device));
    let ptr_a = a.as_ptr();
    let host: Vec<f64> = a.to_vec();
    assert_eq!(host, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_ne!(host.as_ptr(), ptr_a);
    let moved: Vec<f64> = a.into_vec();
    assert_eq!(moved, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(moved.as_ptr(), ptr_a);

    // Backend raw-buffer route: `to_raw_f` copies a 1-D tensor and `into_raw`
    // moves it here; on this CPU device the raw buffer is a `Vec<f64>`.
    let b = rt::arange((6.0, &device));
    let ptr_b = b.as_ptr();
    let raw: Vec<f64> = b.to_raw_f().unwrap();
    assert_eq!(raw, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_ne!(raw.as_ptr(), ptr_b);
    let raw_moved: Vec<f64> = b.into_raw();
    assert_eq!(raw_moved, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(raw_moved.as_ptr(), ptr_b);

    // A 1-D owned tensor whose layout is strided: the gather copies the visible
    // elements into a new buffer.
    let base = rt::arange((6.0, &device));
    let strided = base.i(slice!(None, None, 2)).into_owned_keep_layout();
    let ptr_s = strided.as_ptr();
    assert_eq!(strided.stride(), &[2]);
    let raw_strided: Vec<f64> = strided.into_raw();
    assert_eq!(raw_strided, vec![0.0, 2.0, 4.0]);
    assert_ne!(raw_strided.as_ptr(), ptr_s);

    // Tensor-to-tensor transfer accepts any rank and keeps the layout.
    let mat = rt::arange((6.0, &device)).into_shape([2, 3]);
    let ptr_mat = mat.as_ptr();
    let on_serial: Tensor<f64, DeviceCpuSerial> = mat.change_device(&serial);
    assert!(on_serial.device().same_device(&serial));
    assert_eq!(on_serial.shape(), &[2, 3]);
    assert_eq!(on_serial.stride(), &[3, 1]);
    assert_eq!(on_serial.as_ptr(), ptr_mat);
    assert_eq!(on_serial[[1, 2]], 5.0);

    // The Vec/raw routes accept only 1-D tensors; flatten a matrix first.
    let mat2 = rt::arange((6.0, &device)).into_shape([2, 3]);
    let flat = mat2.into_shape(-1);
    assert_eq!(flat.shape(), &[6]);
    let flat_host: Vec<f64> = flat.to_vec();
    assert_eq!(flat_host, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    println!("{:?}", host);
    // output: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    println!("{:?}", moved.as_ptr() == ptr_a);
    // output: true
    println!("{:?}", raw_moved.as_ptr() == ptr_b);
    // output: true
    println!("{:?}", raw_strided);
    // output: [0.0, 2.0, 4.0]
    println!("{:?}", raw_strided.as_ptr() == ptr_s);
    // output: false
    println!("{:?}", flat_host);
    // output: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    println!("{:?}", on_serial.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    // ANCHOR_END: device_conv_05
}

#[test]
fn example_device_conv_06() {
    // ANCHOR: device_conv_06
    // CPU BLAS device types are re-exported by the `rstsr` prelude.
    use rstsr::prelude::DeviceOpenBLAS;

    let mut serial = DeviceCpuSerial::default();
    serial.set_default_order(RowMajor);
    let mut faer = DeviceFaer::new(2);
    faer.set_default_order(RowMajor);
    let mut openblas = DeviceOpenBLAS::new(2);
    openblas.set_default_order(RowMajor);

    // Implemented CPU edges: in this build the serial, Faer and CPU BLAS
    // devices convert to and from each other and to themselves.
    let a = rt::arange((6.0, &serial)).into_shape([2, 3]);
    let ptr_a = a.as_ptr();
    let on_faer: Tensor<f64, DeviceFaer> = a.change_device(&faer);
    assert!(on_faer.device().same_device(&faer));
    assert_eq!(on_faer.as_ptr(), ptr_a);
    assert_eq!(on_faer.shape(), &[2, 3]);
    assert_eq!(on_faer.stride(), &[3, 1]);
    assert_eq!(on_faer[[1, 2]], 5.0);

    let on_blas: Tensor<f64, DeviceOpenBLAS> = on_faer.change_device(&openblas);
    assert!(on_blas.device().same_device(&openblas));
    assert_eq!(on_blas.as_ptr(), ptr_a);
    assert_eq!(on_blas.stride(), &[3, 1]);
    assert_eq!(on_blas[[1, 2]], 5.0);

    let back: Tensor<f64, DeviceCpuSerial> = on_blas.change_device(&serial);
    assert!(back.device().same_device(&serial));
    assert_eq!(back.as_ptr(), ptr_a);
    assert_eq!(back.stride(), &[3, 1]);
    assert_eq!(back[[1, 2]], 5.0);

    // A CPU BLAS device has no direct edge to a backend that only converts
    // with serial or Faer; route through one of those CPU devices.
    let b = rt::arange((6.0, &openblas)).into_shape([2, 3]);
    let ptr_b = b.as_ptr();
    let routed: Tensor<f64, DeviceFaer> = b.change_device(&serial).change_device(&faer);
    assert!(routed.device().same_device(&faer));
    assert_eq!(routed.as_ptr(), ptr_b);
    assert_eq!(routed.shape(), &[2, 3]);
    assert_eq!(routed.stride(), &[3, 1]);
    assert_eq!(routed[[1, 2]], 5.0);

    println!("{:?}", back.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:?}", routed.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:}", routed);
    // output:
    // [[ 0 1 2]
    //  [ 3 4 5]]
    // ANCHOR_END: device_conv_06
}
