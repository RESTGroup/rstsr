use rstsr::prelude::*;

#[test]
fn workflow_with_output_01() {
    // ANCHOR: workflow_with_output_01
    // Allocate the output once; every _with_output call writes into this buffer.
    let a = rt::arange((1.0, 7.0)).into_shape([2, 3]);
    let b = rt::arange((10.0, 40.0, 10.0));
    let mut out: Tensor<f64, _> = rt::full(([2, 3], -1.0));
    let out_ptr = out.as_ptr();

    // add_with_output overwrites every element, so prior contents (here -1) are irrelevant.
    rt::add_with_output(&a, &b, &mut out);
    assert_eq!(out.as_ptr(), out_ptr);
    assert_eq!(out.shape(), &[2, 3]);
    assert!(rt::allclose(&out, &rt::add(&a, &b), None));

    // Reuse the same scratch buffer for another call; no new output is allocated.
    rt::mul_with_output(&a, &b, &mut out);
    assert_eq!(out.as_ptr(), out_ptr);
    assert!(rt::allclose(&out, &rt::mul(&a, &b), None));

    println!("{out}");
    // output:
    // [[ 10 40 90]
    //  [ 40 100 180]]
    // ANCHOR_END: workflow_with_output_01
}

#[test]
fn workflow_matmul_from_01() {
    // ANCHOR: workflow_matmul_from_01
    let a = rt::asarray(vec![1.0, 2.0, 3.0, 4.0]).into_shape([2, 2]);
    let b = rt::asarray(vec![5.0, 6.0, 7.0, 8.0]).into_shape([2, 2]);
    // One preallocated output; matmul_from writes into it without allocating a result.
    let mut c: Tensor<f64, _> = rt::full(([2, 2], f64::NAN));
    let c_ptr = c.as_ptr();

    // beta = 0 does not read c, so the NaN initialization is overwritten.
    rt::matmul_from(&mut c, &a, &b, 1.0, 0.0);
    assert_eq!(c.as_ptr(), c_ptr);
    assert!(rt::allclose(&c, &rt::matmul(&a, &b), None));

    // Reuse c with scaling: c = beta * c + alpha * (a @ b).
    rt::matmul_from(&mut c, &a, &b, 2.0, 1.0);
    assert_eq!(c.as_ptr(), c_ptr);
    let expected = rt::asarray(vec![57.0, 66.0, 129.0, 150.0]).into_shape([2, 2]);
    assert!(rt::allclose(&c, &expected, None));

    // matmul allocates a fresh result on each call, while matmul_from reuses c.
    let fresh_1 = rt::matmul(&a, &b);
    let fresh_2 = rt::matmul(&a, &b);
    assert_ne!(fresh_1.as_ptr(), c_ptr);
    assert_ne!(fresh_2.as_ptr(), c_ptr);
    assert_ne!(fresh_1.as_ptr(), fresh_2.as_ptr());

    println!("{c}");
    // output:
    // [[ 57 66]
    //  [ 129 150]]
    // ANCHOR_END: workflow_matmul_from_01
}

#[test]
fn workflow_triangle_01() {
    // ANCHOR: workflow_triangle_01
    // Two symmetric 3x3 matrices stacked along a batch axis.
    let a =
        rt::asarray(vec![1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 8.0, 10.0, 11.0, 9.0, 11.0, 12.0])
            .into_shape([2, 3, 3]);

    // Pack the lower triangle of both matrices at once: [2, 3, 3] -> [2, 6].
    let packed = a.pack_tril();
    assert_eq!(packed.shape(), &[2, 6]);
    let expected_packed =
        rt::asarray(vec![1.0, 2.0, 4.0, 3.0, 5.0, 6.0, 7.0, 8.0, 10.0, 9.0, 11.0, 12.0]).into_shape([2, 6]);
    assert!(rt::allclose(&packed, &expected_packed, None));

    // Unpack to symmetric matrices, or to lower-triangular ones with FlagSymm::N.
    let restored = packed.unpack_tril(FlagSymm::Sy);
    assert_eq!(restored.shape(), &[2, 3, 3]);
    assert!(rt::allclose(&restored, &a, None));
    let lower = packed.unpack_tril(FlagSymm::N);
    assert!(rt::allclose(&lower, &rt::tril(&a), None));

    // pack_tri_with_output writes into a caller-provided buffer instead of allocating.
    let mut packed_buf: Tensor<f64, _> = rt::full(([2, 6], 0.0));
    let packed_ptr = packed_buf.as_ptr();
    rt::pack_tri_with_output(&a, FlagUpLo::L, &mut packed_buf);
    assert_eq!(packed_buf.as_ptr(), packed_ptr);
    assert!(rt::allclose(&packed_buf, &packed, None));

    println!("{packed}");
    // output:
    // [[ 1 2 4 3 5 6]
    //  [ 7 8 10 9 11 12]]
    println!("{restored}");
    // output:
    // [[[ 1 2 3]
    //   [ 2 4 5]
    //   [ 3 5 6]]
    //
    //  [[ 7 8 9]
    //   [ 8 10 11]
    //   [ 9 11 12]]]
    // ANCHOR_END: workflow_triangle_01
}

#[test]
fn workflow_diagonal_01() {
    // ANCHOR: workflow_diagonal_01
    let a = rt::arange((1.0, 25.0)).into_shape([2, 3, 4]);
    let a_ptr = a.as_ptr();

    // Default axes (0, 1): axis 2 remains, and the diagonal is appended last.
    let default_axes = a.diagonal(None);
    assert_eq!(default_axes.shape(), &[4, 2]);

    // Explicit axes (offset, axis1, axis2) = (0, 0, 2): axis 1 remains.
    let d = a.diagonal((0, 0, 2));
    assert_eq!(d.shape(), &[3, 2]);
    assert_eq!(d.as_ptr(), a_ptr); // view, no data copy
    let expected = rt::asarray(vec![1.0, 14.0, 5.0, 18.0, 9.0, 22.0]).into_shape([3, 2]);
    assert!(rt::allclose(&d, &expected, None));

    // diag extracts an owned diagonal from a 2-D tensor, or builds one from a 1-D tensor.
    let m = rt::arange((1.0, 10.0)).into_shape([3, 3]);
    let extracted = rt::diag(&m);
    assert_eq!(extracted.shape(), &[3]);
    assert_ne!(extracted.as_ptr(), m.as_ptr()); // diag owns a copy
    assert!(rt::allclose(&extracted, &rt::asarray(vec![1.0, 5.0, 9.0]), None));

    let v = rt::asarray(vec![2.0, 3.0, 4.0]);
    let constructed = rt::diag(&v);
    assert_eq!(constructed.shape(), &[3, 3]);
    let expected_diag = rt::asarray(vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]).into_shape([3, 3]);
    assert!(rt::allclose(&constructed, &expected_diag, None));

    println!("{d}");
    // output:
    // [[ 1 14]
    //  [ 5 18]
    //  [ 9 22]]
    println!("{extracted}");
    // output: [ 1 5 9]
    println!("{constructed}");
    // output:
    // [[ 2 0 0]
    //  [ 0 3 0]
    //  [ 0 0 4]]
    // ANCHOR_END: workflow_diagonal_01
}

#[test]
fn workflow_cow_flow_01() {
    // ANCHOR: workflow_cow_flow_01
    let a = rt::arange((1.0, 7.0)).into_shape([2, 3]);
    let a_ptr = a.as_ptr();

    // A view reads the existing buffer directly; only the result of add is allocated.
    let view = a.view();
    assert_eq!(view.as_ptr(), a_ptr);
    let ones: Tensor<f64, _> = rt::ones([2, 3]);
    let from_view = rt::add(&view, &ones);
    assert_ne!(from_view.as_ptr(), a_ptr);
    let expected_view = rt::asarray(vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).into_shape([2, 3]);
    assert!(rt::allclose(&from_view, &expected_view, None));

    // A contiguous reshape returns a view-backed Cow: no copy yet.
    let reshaped = a.reshape([3, 2]);
    assert!(!reshaped.is_owned());
    assert_eq!(reshaped.as_ptr(), a_ptr);
    let ones32: Tensor<f64, _> = rt::ones([3, 2]);
    let from_cow = rt::add(&reshaped, &ones32);
    let expected_cow = rt::asarray(vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).into_shape([3, 2]);
    assert!(rt::allclose(&from_cow, &expected_cow, None));

    // An owned result keeps its buffer through into_cow, and the next same-shape op reuses it.
    let owned = rt::add(&a, &ones);
    let owned_ptr = owned.as_ptr();
    let owned_cow = owned.into_cow();
    assert!(owned_cow.is_owned());
    assert_eq!(owned_cow.as_ptr(), owned_ptr);
    let scale = rt::asarray(vec![1.0, 2.0, 3.0]); // broadcasts to [2, 3]
    let scaled = owned_cow * &scale;
    assert_eq!(scaled.as_ptr(), owned_ptr);
    assert_eq!(scaled.shape(), &[2, 3]);
    let expected_scaled = rt::asarray(vec![2.0, 6.0, 12.0, 5.0, 12.0, 21.0]).into_shape([2, 3]);
    assert!(rt::allclose(&scaled, &expected_scaled, None));

    println!("{from_view}");
    // output:
    // [[ 2 3 4]
    //  [ 5 6 7]]
    println!("{from_cow}");
    // output:
    // [[ 2 3]
    //  [ 4 5]
    //  [ 6 7]]
    println!("{scaled}");
    // output:
    // [[ 2 6 12]
    //  [ 5 12 21]]
    // ANCHOR_END: workflow_cow_flow_01
}

#[test]
fn workflow_no_loop_01() {
    // ANCHOR: workflow_no_loop_01
    let x = rt::arange((1.0, 4.0));
    let y = rt::arange((1.0, 5.0));

    // Broadcast a column (3, 1) against a row (1, 4) instead of a nested loop.
    let x_col = x.reshape([3, 1]);
    let y_row = y.reshape([1, 4]);
    let outer = &x_col * &y_row;
    let mut manual_outer: Tensor<f64, _> = rt::zeros([3, 4]);
    for i in 0..3 {
        for j in 0..4 {
            manual_outer[[i, j]] = x[[i]] * y[[j]];
        }
    }
    assert_eq!(outer.shape(), &[3, 4]);
    assert!(rt::allclose(&outer, &manual_outer, None));

    // Stack the three rows at once instead of filling a matrix row by row.
    let t = rt::arange((1.0, 5.0));
    let doubled = &t * 2.0;
    let shifted = &t + 10.0;
    let rows = rt::stack([&t, &doubled, &shifted]);
    let mut manual_rows: Tensor<f64, _> = rt::zeros([3, 4]);
    for j in 0..4 {
        manual_rows[[0, j]] = t[[j]];
        manual_rows[[1, j]] = t[[j]] * 2.0;
        manual_rows[[2, j]] = t[[j]] + 10.0;
    }
    assert_eq!(rows.shape(), &[3, 4]);
    assert!(rt::allclose(&rows, &manual_rows, None));

    println!("{outer}");
    // output:
    // [[ 1 2 3 4]
    //  [ 2 4 6 8]
    //  [ 3 6 9 12]]
    println!("{rows}");
    // output:
    // [[ 1 2 3 4]
    //  [ 2 4 6 8]
    //  [ 11 12 13 14]]
    // ANCHOR_END: workflow_no_loop_01
}
