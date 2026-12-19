//! Listings for device-order interoperability at algorithm boundaries.
//!
//! CPU-only: the serial and Faer devices of `rstsr-core`. Device order is a
//! runtime setting of a device value; the tensors keep the layout they were
//! built with.

use rstsr::prelude::*;

#[test]
fn example_order_interop_01() {
    // ANCHOR: order_interop_01
    // Column-major main program.
    let mut device = DeviceFaer::new(2);
    device.set_default_order(ColMajor);

    let existing = rt::arange((6.0, &device)).into_shape([2, 3]);
    let peer = rt::arange((6.0, &device)).into_shape([2, 3]);
    let col_sum = &existing + &peer;

    // Change the order kept by the device value used for later work.
    device.set_default_order(RowMajor);
    let created = rt::arange((6.0, &device)).into_shape([2, 3]);
    let row_sum = &created + &created;

    // Existing tensors and earlier results keep their layout and device snapshot.
    assert_eq!(existing.stride(), &[1, 2]);
    assert!(existing.f_contig());
    assert_eq!(col_sum.stride(), &[1, 2]);
    assert_eq!(existing.device().default_order(), ColMajor);
    assert_eq!(col_sum.device().default_order(), ColMajor);
    assert!(!existing.device().same_device(&device));

    // Later creations and results on the changed device value use row-major.
    assert_eq!(device.default_order(), RowMajor);
    assert_eq!(created.stride(), &[3, 1]);
    assert!(created.c_contig());
    assert_eq!(row_sum.stride(), &[3, 1]);
    assert_eq!(existing[[0, 1]], 2.0);
    assert_eq!(created[[0, 1]], 1.0);
    assert_eq!(col_sum[[0, 1]], 4.0);
    assert_eq!(row_sum[[0, 1]], 2.0);

    println!("{:?}", existing.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:?}", existing.device().default_order());
    // output: F
    println!("{:?}", created.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:}", col_sum);
    // output:
    // [[ 0 4 8]
    //  [ 2 6 10]]
    println!("{:}", row_sum);
    // output:
    // [[ 0 2 4]
    //  [ 6 8 10]]
    // ANCHOR_END: order_interop_01
}

#[test]
fn example_order_interop_02() {
    // ANCHOR: order_interop_02
    let mut device_col = DeviceFaer::new(2);
    device_col.set_default_order(ColMajor);
    let mut device_row = DeviceFaer::new(2);
    device_row.set_default_order(RowMajor);

    // The caller works in column-major and hands an input to the algorithm.
    let a: Tensor<f64, DeviceFaer> = rt::arange((6.0, &device_col)).into_shape([2, 3]);
    let ptr_a = a.as_ptr();
    assert_eq!(a.stride(), &[1, 2]);
    assert!(a.f_contig());

    // Crossing to the algorithm re-homes the buffer; layout and values are kept.
    let a_row: Tensor<f64, DeviceFaer> = a.change_device(&device_row);
    assert!(a_row.device().same_device(&device_row));
    assert_eq!(a_row.device().default_order(), RowMajor);
    assert_eq!(a_row.as_ptr(), ptr_a);
    assert_eq!(a_row.shape(), &[2, 3]);
    assert_eq!(a_row.stride(), &[1, 2]);
    assert!(a_row.f_contig());
    assert_eq!(a_row[[0, 1]], 2.0);
    assert_eq!(a_row[[1, 0]], 1.0);

    // Inside the algorithm, new work and results follow the row-major device value.
    let row_b = rt::arange((6.0, &device_row)).into_shape([2, 3]);
    assert_eq!(row_b.stride(), &[3, 1]);
    let out = &a_row + &row_b;
    assert!(out.device().same_device(&device_row));
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(out.stride(), &[3, 1]);
    assert_eq!(out[[0, 1]], 3.0);
    assert_eq!(out[[1, 2]], 10.0);

    // Returning the result re-homes it; the row-major layout and values are kept.
    let ptr_out = out.as_ptr();
    assert!(!out.device().same_device(&device_col));
    let back: Tensor<f64, DeviceFaer> = out.change_device(&device_col);
    assert!(back.device().same_device(&device_col));
    assert_eq!(back.device().default_order(), ColMajor);
    assert_eq!(back.as_ptr(), ptr_out);
    assert_eq!(back.shape(), &[2, 3]);
    assert_eq!(back.stride(), &[3, 1]);
    assert!(back.c_contig());
    assert_eq!(back[[0, 1]], 3.0);
    assert_eq!(back[[1, 2]], 10.0);

    // The caller's device value was not modified; new caller work is column-major.
    assert_eq!(device_col.default_order(), ColMajor);
    let col_next = rt::arange((6.0, &device_col)).into_shape([2, 3]);
    let continued = &back + &col_next;
    assert_eq!(col_next.stride(), &[1, 2]);
    assert_eq!(continued.stride(), &[1, 2]);
    assert_eq!(continued[[0, 1]], 5.0);
    assert_eq!(continued[[1, 2]], 15.0);

    println!("{:?}", a_row.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:?}", back.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:}", back);
    // output:
    // [[ 0 3 6]
    //  [ 4 7 10]]
    println!("{:?}", device_col.default_order());
    // output: F
    println!("{:?}", col_next.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:}", continued);
    // output:
    // [[ 0 5 10]
    //  [ 5 10 15]]
    // ANCHOR_END: order_interop_02
}

#[test]
fn example_order_interop_04() {
    // ANCHOR: order_interop_04
    let mut device = DeviceFaer::new(2);
    device.set_default_order(ColMajor);

    // A tensor that still carries the row-major layout from the algorithm.
    let base = rt::arange((6.0, &device)).into_shape([2, 3]);
    let row: TensorCow<'_, f64, DeviceFaer, [usize; 2]> = base.to_layout([2, 3].c());
    let ptr_row = row.as_ptr();
    assert!(row.c_contig());
    assert_eq!(row.stride(), &[3, 1]);

    // A runtime FlagOrder chooses the requested contiguous order.
    let order = ColMajor;
    let col: TensorCow<'_, f64, DeviceFaer, [usize; 2]> = row.to_contig(order);
    assert!(col.f_contig());
    assert!(col.is_owned());
    assert_eq!(col.stride(), &[1, 2]);
    assert_ne!(col.as_ptr(), ptr_row);
    assert_eq!(col[[0, 1]], 2.0);
    assert_eq!(col[[1, 0]], 1.0);

    // Already contiguous in the requested order: a view, without a copy.
    let same: TensorCow<'_, f64, DeviceFaer, [usize; 2]> = row.to_contig(RowMajor);
    assert!(same.is_ref());
    assert_eq!(same.stride(), &[3, 1]);
    assert_eq!(same.as_ptr(), ptr_row);

    // A layout value can be passed directly instead of an order flag.
    let by_layout: TensorCow<'_, f64, DeviceFaer, [usize; 2]> = row.to_layout([2, 3].f());
    assert!(by_layout.f_contig());
    assert!(by_layout.is_owned());
    assert_eq!(by_layout.stride(), &[1, 2]);
    assert_ne!(by_layout.as_ptr(), ptr_row);
    assert_eq!(by_layout[[0, 1]], 2.0);

    // Consuming form: the owned result has the requested contiguous layout.
    let base2 = rt::arange((6.0, &device)).into_shape([2, 3]);
    let row2: TensorCow<'_, f64, DeviceFaer, [usize; 2]> = base2.to_layout([2, 3].c());
    let ptr_row2 = row2.as_ptr();
    let owned: Tensor<f64, DeviceFaer, [usize; 2]> = row2.into_contig(order);
    assert!(owned.f_contig());
    assert_eq!(owned.shape(), &[2, 3]);
    assert_eq!(owned.stride(), &[1, 2]);
    assert_ne!(owned.as_ptr(), ptr_row2);
    assert_eq!(owned[[0, 1]], 2.0);

    println!("{:?}", row.layout());
    // output:
    // 2-Dim, contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:?}", col.layout());
    // output:
    // 2-Dim, contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:?}", same.layout());
    // output:
    // 2-Dim, contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:?}", by_layout.layout());
    // output:
    // 2-Dim, contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:?}", owned.layout());
    // output:
    // 2-Dim, contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    // ANCHOR_END: order_interop_04
}

#[test]
fn example_order_interop_05() {
    // ANCHOR: order_interop_05
    let mut device_col = DeviceFaer::new(2);
    device_col.set_default_order(ColMajor);
    let mut device_row = DeviceFaer::new(2);
    device_row.set_default_order(RowMajor);

    // A tensor created under the column-major default order.
    let a = rt::arange((6.0, &device_col)).into_shape([2, 3]);
    let ptr_a = a.as_ptr();
    assert_eq!(a.stride(), &[1, 2]);
    assert_eq!(a.raw(), &vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

    // Crossing to the row-major device re-homes the buffer; it does not
    // transpose, copy or reinterpret the data.
    let b: Tensor<f64, DeviceFaer> = a.change_device(&device_row);
    assert!(b.device().same_device(&device_row));
    assert_eq!(b.as_ptr(), ptr_a);
    assert_eq!(b.raw().as_ptr(), ptr_a);
    assert_eq!(b.stride(), &[1, 2]);
    assert!(b.f_contig());
    assert_eq!(b.raw(), &vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(b[[0, 1]], 2.0);
    assert_eq!(b[[1, 0]], 1.0);

    // Creating the same flat sequence under the row-major order gives the
    // other logical values at the same indices.
    let fresh = rt::arange((6.0, &device_row)).into_shape([2, 3]);
    assert_eq!(fresh.stride(), &[3, 1]);
    assert_eq!(fresh[[0, 1]], 1.0);
    assert_eq!(fresh[[1, 0]], 3.0);
    assert_ne!(b.stride(), fresh.stride());

    // Only an explicit layout conversion rearranges the memory.
    let row_layout = b.to_contig(RowMajor);
    assert_eq!(row_layout.stride(), &[3, 1]);
    assert_eq!(row_layout[[0, 1]], 2.0);
    assert_eq!(row_layout[[1, 0]], 1.0);
    assert_ne!(row_layout.as_ptr(), b.as_ptr());

    println!("{:?}", b.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:?}", fresh.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:?}", row_layout.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:}", b);
    // output:
    // [[ 0 2 4]
    //  [ 1 3 5]]
    println!("{:}", fresh);
    // output:
    // [[ 0 1 2]
    //  [ 3 4 5]]
    // ANCHOR_END: order_interop_05
}

#[test]
fn example_order_interop_06() {
    // ANCHOR: order_interop_06
    let mut device = DeviceFaer::new(2);
    device.set_default_order(ColMajor);
    let vec = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];

    // Same device value, explicitly different layouts.
    let row = rt::asarray((&vec, [2, 3].c(), &device));
    let col = rt::asarray((&vec, [2, 3].f(), &device));
    assert!(row.device().same_device(col.device()));
    assert_eq!(row.stride(), &[3, 1]);
    assert_eq!(col.stride(), &[1, 2]);
    assert_eq!(row[[0, 1]], 1.0);
    assert_eq!(col[[0, 1]], 2.0);

    // Elementwise operations combine them; the guard checks `same_device`,
    // not equality of layouts (rstsr-core/src/tensor/operators/op_binary_arithmetic.rs).
    let sum = &row + &col;
    assert_eq!(sum.stride(), &[1, 2]);
    assert_eq!(sum[[0, 1]], 3.0);
    assert_eq!(sum[[1, 2]], 10.0);

    println!("{:?}", row.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 3], stride: [3, 1], offset: 0
    println!("{:?}", col.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:?}", sum.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 3], stride: [1, 2], offset: 0
    println!("{:}", sum);
    // output:
    // [[ 0 3 6]
    //  [ 4 7 10]]
    // ANCHOR_END: order_interop_06
}

#[test]
#[should_panic(expected = "DeviceMismatch")]
fn example_order_interop_06_panics() {
    // ANCHOR: order_interop_06_panics
    let vec = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let mut device_row = DeviceFaer::new(2);
    device_row.set_default_order(RowMajor);
    let mut device_col = DeviceFaer::new(2);
    device_col.set_default_order(ColMajor);

    let a = rt::asarray((&vec, [2, 3].c(), &device_row));
    let b = rt::asarray((&vec, [2, 3].f(), &device_col));
    assert!(!a.device().same_device(b.device()));

    // The guard is the `same_device` assertion in
    // rstsr-core/src/tensor/operators/op_binary_arithmetic.rs.
    let _ = &a + &b;
    // panics:
    // Error::DeviceMismatch : a.device().same_device(b.device())
    // ANCHOR_END: order_interop_06_panics
}

#[test]
#[should_panic(expected = "InvalidLayout")]
fn example_order_interop_06_layout_panics() {
    // ANCHOR: order_interop_06_layout_panics
    let mut device = DeviceFaer::new(2);
    device.set_default_order(ColMajor);
    let vec_a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = rt::asarray((&vec_a, [2, 3].c(), &device));
    let vec_b = vec![1.0, 0.0, -1.0];
    let b = rt::asarray((&vec_b, [3], &device));
    assert!(a.device().same_device(b.device()));

    // The device values match, but broadcasting under the column-major default
    // order rejects these shapes (rstsr-common/src/layout/broadcast.rs).
    let _ = &a * &b;
    // panics:
    // Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3
    // ANCHOR_END: order_interop_06_layout_panics
}
