use rstsr_core::prelude::*;

#[test]
fn example_basic_arithmetics() {
    // ANCHOR: basic_arithmetics_01
    let a = rt::arange(5.0);
    let b = rt::arange(5.0) + 1.0;

    let c = &a + &b;
    println!("{:}", c);
    // output: [ 1 3 5 7 9]

    let d = &a / &b;
    println!("{:6.3}", d);
    // output: [ 0.000 0.500 0.667 0.750 0.800]

    let e = 2.0 * &a;
    println!("{:}", e);
    // output: [ 0 2 4 6 8]
    // ANCHOR_END: basic_arithmetics_01

    // ANCHOR: basic_arithmetics_02
    let mat = rt::arange(12).into_shape([3, 4]);
    let vec = rt::arange(4).into_shape([4]);

    // matrix multiplication
    let res = &mat % mat.t();
    println!("{:3}", res);
    // output:
    // [[  14  38  62]
    //  [  38 126 214]
    //  [  62 214 366]]

    // matrix-vector multiplication
    let res = &mat % &vec;
    println!("{:}", res);
    // output: [ 14 38 62]

    // vector-matrix multiplication
    let res = &vec % &mat.t();
    println!("{:}", res);
    // output: [ 14 38 62]

    // vector inner dot
    let res = &vec % &vec;
    println!("{:}", res);
    // output: 14
    // ANCHOR_END: basic_arithmetics_02

    // ANCHOR: basic_arithmetics_03
    let a = rt::asarray(vec![true, true, false, false]);
    let b = rt::asarray(vec![true, false, true, false]);

    // bitwise xor
    let c = a ^ b;
    println!("{:?}", c);
    // output: [false true true false]

    let a = rt::asarray(vec![9, 7, 5, 3]);
    let b = rt::asarray(vec![5, 6, 7, 8]);

    // shift left
    let c = a << b;
    println!("{:?}", c);
    // output: [ 288 448 640 768]
    // ANCHOR_END: basic_arithmetics_03
}

#[test]
fn example_op_percent() {
    // ANCHOR: star_as_elem_mult
    let mat = rt::arange(12).into_shape([3, 4]);
    let vec = rt::arange(4);

    // element-wise matrix multiplication
    let c = &mat * &mat;
    println!("{:3}", c);
    // output:
    // [[   0   1   4   9]
    //  [  16  25  36  49]
    //  [  64  81 100 121]]

    // element-wise matrix-vector multiplication (broadcasting involved)
    let d = &mat * &vec;
    println!("{:2}", d);
    // output:
    // [[  0  1  4  9]
    //  [  0  5 12 21]
    //  [  0  9 20 33]]

    // element-wise vector multiplication
    let e = &vec * &vec;
    println!("{:}", e);
    // output: [ 0 1 4 9]
    // ANCHOR_END: star_as_elem_mult

    // ANCHOR: true_rem
    let a = rt::arange(6);

    // remainder to scalar
    let c = rt::rem(&a, 3);
    println!("{:}", c);
    // output: [ 0 1 2 0 1 2]

    // remainder to array
    let b = rt::asarray(vec![3, 2, 3, 3, 2, 2]);
    let c = rt::rem(&a, &b);
    println!("{:}", c);
    // output: [ 0 1 2 0 0 1]
    // ANCHOR_END: true_rem
}

#[test]
fn example_op_percent_confusing() {
    // ANCHOR: confusing_percent_01
    let a = rt::arange(6);
    let b = rt::asarray(vec![3, 2, 3, 3, 2, 2]);

    // remainder to array
    let c = rt::rem(&a, &b);
    println!("{:}", c);
    // output: [ 0 1 2 0 0 1]
    // ANCHOR_END: confusing_percent_01

    // ANCHOR: confusing_percent_02
    // inner product (due to override to `Rem`)
    let c = a.view().rem(&b);
    println!("{:}", c);
    // output: 35
    // ANCHOR_END: confusing_percent_02
}

#[test]
fn example_lt_os_mp2() {
    // ANCHOR: lt_os_mp2_01
    // task definition
    let (naux, nocc, nvir) = (8, 2, 4); // subscripts (P, i, a)
    let y = rt::arange(naux * nocc * nvir).into_shape([naux, nocc, nvir]);
    let ei = rt::arange(nocc);
    let ea = rt::arange(nvir);
    // ANCHOR_END: lt_os_mp2_01

    // ANCHOR: lt_os_mp2_02
    // elementwise multiplication with broadcasting
    // `None` means inserting axis, equivalent to `np.newaxis` in NumPy or `NewAxis` in RSTSR
    let converted_y = &y * ei.slice((None, .., None)) * ea.slice((None, None, ..));
    // ANCHOR_END: lt_os_mp2_02
    println!("{:3}", converted_y);

    // ANCHOR: lt_os_mp2_03
    // elementwise multiplication with simplified broadcasting
    let converted_y = &y * &ei.slice((.., None)) * &ea;
    // ANCHOR_END: lt_os_mp2_03
    println!("{:3}", converted_y);

    // ANCHOR: lt_os_mp2_04
    // optimize for memory access cost
    let converted_y = &y * (&ei.slice((.., None)) * &ea);
    // ANCHOR_END: lt_os_mp2_04
    println!("{:3}", converted_y);
}

#[test]
fn example_ao2mo_vo() {
    // ANCHOR: ao2mo_vo_01
    // task definition
    let (naux, nocc, nvir, nao, _) = (8, 2, 4, 6, 6); // subscripts (P, i, a, μ, ν)
    let y_ao = rt::arange((naux * nao * nao) as f64).into_shape([naux, nao, nao]);
    let c_occ = rt::arange((nao * nocc) as f64).into_shape([nao, nocc]);
    let c_vir = rt::arange((nao * nvir) as f64).into_shape([nao, nvir]);
    // ANCHOR_END: ao2mo_vo_01

    // ANCHOR: ao2mo_vo_02
    let y_mo = &c_occ.t() % &y_ao % &c_vir;
    println!("{:?}", y_mo.layout());
    // ANCHOR_END: ao2mo_vo_02

    // ANCHOR: ao2mo_vo_03
    use rayon::prelude::*;
    let y_mo: Tensor<f64> = unsafe { rt::empty([naux, nocc, nvir]) };
    (0..naux).into_par_iter().for_each(|p| {
        let mut y_mo = unsafe { y_mo.force_mut() };
        y_mo.i_mut(p).assign(&c_occ.t() % &y_ao.i(p) % &c_vir);
    });
    // ANCHOR_END: ao2mo_vo_03
}

#[test]
fn example_memory_aspects() {
    let a = rt::arange(5.0);
    let b = rt::arange(5.0) + 1.0;

    // ANCHOR: memory_aspects_01
    // arithmetic by reference
    let c = &a + &b;

    // arithmetic by view
    let d = a.view() * b.view();

    // generating a view is cheap, given tensor is large
    let a_view = a.view();
    let b_view = b.view();
    let e = a_view * b_view;
    // ANCHOR_END: memory_aspects_01
    println!("{:}", c);
    println!("{:}", d);
    println!("{:}", e);

    // ANCHOR: memory_aspects_02
    let a = rt::arange(5.0);
    let b = rt::arange(5.0) + 1.0;
    let ptr_a = a.as_ptr();
    // if sure that `a` is not used anymore, pass `a` by value instead of reference
    let c = a + &b;
    let ptr_c = c.as_ptr();
    // raw data of `a` is reused in `c`
    // similar to `a += &b; let c = a;`
    assert_eq!(ptr_a, ptr_c);
    // ANCHOR_END: memory_aspects_02
}

#[test]
fn example_bcast_shape() {
    // ANCHOR: bcast_shape_01
    // RowMajor aligns from the last axis: missing leading axes are new size-1 axes.
    let a = vec![8, 1, 6, 1];
    let b = vec![7, 1, 5];
    let row = rt::broadcast_shapes(&[a, b], RowMajor);
    assert_eq!(row, vec![8, 7, 6, 5]);

    // ColMajor aligns from the first axis: missing trailing axes are new size-1 axes.
    let a = vec![1, 6, 1, 8];
    let b = vec![5, 1, 7];
    let col = rt::broadcast_shapes(&[a, b], ColMajor);
    assert_eq!(col, vec![5, 6, 7, 8]);

    // Aligned extents must match, or one of them must be 1; a missing axis counts as 1.
    assert_eq!(rt::broadcast_shapes(&[vec![2, 3], vec![3]], RowMajor), vec![2, 3]);
    assert_eq!(rt::broadcast_shapes(&[vec![2, 3], vec![2]], ColMajor), vec![2, 3]);

    println!("{row:?}");
    // output: [8, 7, 6, 5]
    println!("{col:?}");
    // output: [5, 6, 7, 8]
    // ANCHOR_END: bcast_shape_01
}

#[test]
fn example_bcast_rowmajor() {
    // ANCHOR: bcast_rowmajor_01
    let mut device = DeviceCpuSerial::default();
    device.set_default_order(RowMajor);

    // The same logical matrix and storage as the ColMajor pair; `.c()` pins storage.
    let a = rt::asarray((vec![1, 2, 3, 4], [2, 2].c(), &device));
    let v = rt::asarray((vec![10, 20], &device));

    // Same expression and shapes as the pair: the elementwise product is unchanged,
    // but RowMajor aligns v's axis 0 with a's last axis (the column axis).
    let v_b = v.to_broadcast(vec![2, 2]);
    assert_eq!(v_b.shape(), &[2, 2]);
    assert_eq!(v_b.stride(), &[0, 1]);

    // out[i, j] = a[i, j] * v[j]
    let out = &a * &v;
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.stride(), &[2, 1]);
    assert_eq!(out[[0, 0]], 10);
    assert_eq!(out[[0, 1]], 40);
    assert_eq!(out[[1, 0]], 30);
    assert_eq!(out[[1, 1]], 80);

    println!("{:?}", v_b.layout());
    // output:
    // 2-Dim (dyn), contiguous: Custom
    // shape: [2, 2], stride: [0, 1], offset: 0
    println!("{:?}", out.layout());
    // output:
    // 2-Dim (dyn), contiguous: Cc
    // shape: [2, 2], stride: [2, 1], offset: 0
    println!("{:}", out);
    // output:
    // [[ 10 40]
    //  [ 30 80]]
    // ANCHOR_END: bcast_rowmajor_01
}

#[test]
fn example_bcast_colmajor() {
    // ANCHOR: bcast_colmajor_01
    let mut device = DeviceCpuSerial::default();
    device.set_default_order(ColMajor);

    // The same logical matrix and storage as the RowMajor pair.
    let a = rt::asarray((vec![1, 2, 3, 4], [2, 2].c(), &device));
    let v = rt::asarray((vec![10, 20], &device));

    // Same expression and shapes as the pair: the elementwise product is unchanged,
    // but ColMajor aligns v's axis 0 with a's first axis (the row axis).
    let v_b = v.to_broadcast(vec![2, 2]);
    assert_eq!(v_b.shape(), &[2, 2]);
    assert_eq!(v_b.stride(), &[1, 0]);

    // out[i, j] = a[i, j] * v[i]
    let out = &a * &v;
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.stride(), &[1, 2]);
    assert_eq!(out[[0, 0]], 10);
    assert_eq!(out[[0, 1]], 20);
    assert_eq!(out[[1, 0]], 60);
    assert_eq!(out[[1, 1]], 80);

    println!("{:?}", v_b.layout());
    // output:
    // 2-Dim (dyn), contiguous: Custom
    // shape: [2, 2], stride: [1, 0], offset: 0
    println!("{:?}", out.layout());
    // output:
    // 2-Dim (dyn), contiguous: Ff
    // shape: [2, 2], stride: [1, 2], offset: 0
    println!("{:}", out);
    // output:
    // [[ 10 20]
    //  [ 60 80]]
    // ANCHOR_END: bcast_colmajor_01
}

#[test]
fn example_bcast_api() {
    // ANCHOR: bcast_api_01
    let mut device = DeviceCpuSerial::default();
    device.set_default_order(RowMajor);

    let a = rt::arange((3, &device));
    let b = rt::arange((2, &device)).into_shape([2, 1]);

    // broadcast_to returns a view over the input storage (same pointer).
    let a_b = rt::broadcast_to(&a, vec![2, 3]);
    assert_eq!(a_b.shape(), &[2, 3]);
    assert_eq!(a_b.stride(), &[0, 1]);
    assert_eq!(a_b.as_ptr(), a.as_ptr());
    assert_eq!(a_b[[1, 2]], 2);

    // Reference inputs give views; every result has the same broadcast shape.
    let views = rt::broadcast_arrays([&a, &b]);
    assert_eq!(views[0].shape(), views[1].shape());
    assert_eq!(views[0].shape(), &[2, 3]);
    assert_eq!(views[0].stride(), &[0, 1]);
    assert_eq!(views[1].stride(), &[1, 0]);
    assert_eq!(views[0].as_ptr(), a.as_ptr());
    assert_eq!(views[1].as_ptr(), b.as_ptr());
    assert_eq!(views[0][[1, 2]], 2);
    assert_eq!(views[1][[1, 2]], 1);

    // Owned inputs give owned stride-0 tensors that reuse the moved storage.
    let a2 = rt::arange((3, &device));
    let b2 = rt::arange((2, &device)).into_shape([2, 1]);
    let (ptr_a, ptr_b) = (a2.as_ptr(), b2.as_ptr());
    let owned = rt::broadcast_arrays(vec![a2, b2]);
    assert_eq!(owned[0].as_ptr(), ptr_a);
    assert_eq!(owned[1].as_ptr(), ptr_b);
    assert_eq!(owned[0].stride(), &[0, 1]);
    assert_eq!(owned[1].stride(), &[1, 0]);
    assert_eq!(owned[0][[1, 2]], 2);
    assert_eq!(owned[1][[1, 2]], 1);

    println!("{:?}", a_b.layout());
    // output:
    // 2-Dim (dyn), contiguous: Custom
    // shape: [2, 3], stride: [0, 1], offset: 0
    println!("{:}", views[1]);
    // output:
    // [[ 0 0 0]
    //  [ 1 1 1]]
    println!("{:}", owned[0]);
    // output:
    // [[ 0 1 2]
    //  [ 0 1 2]]
    // ANCHOR_END: bcast_api_01
}

#[test]
fn example_bcast_explicit() {
    // ANCHOR: bcast_explicit_01
    let mut row_device = DeviceCpuSerial::default();
    row_device.set_default_order(RowMajor);
    let a = rt::asarray((vec![1, 2, 3, 4], [2, 2].c(), &row_device));
    let v = rt::asarray((vec![10, 20], &row_device));

    // RowMajor implicit: (2,) aligns with the last axis, so v scales columns.
    let implicit = &a * &v;

    // Explicit new axis (`None` is the other spelling): (2,) -> (1, 2).
    let v_row = v.i((NewAxis, ..));
    assert_eq!(v_row.shape(), &[1, 2]);
    let explicit = &a * &v_row;

    // Explicit reshape gives the same (1, 2) shape and the same result.
    let v_reshaped = v.reshape([1, 2]);
    assert_eq!(v_reshaped.shape(), &[1, 2]);
    let explicit_reshape = &a * &v_reshaped;

    // On a ColMajor device, the same explicit (1, 2) shape also scales columns.
    let mut col_device = DeviceCpuSerial::default();
    col_device.set_default_order(ColMajor);
    let a_col = rt::asarray((vec![1, 2, 3, 4], [2, 2].c(), &col_device));
    let v_col = rt::asarray((vec![10, 20], &col_device));
    let v_col_row = v_col.i((NewAxis, ..));
    let explicit_col = &a_col * &v_col_row;

    assert_eq!(implicit.shape(), &[2, 2]);
    assert_eq!(explicit.shape(), &[2, 2]);
    assert_eq!(explicit_reshape.shape(), &[2, 2]);
    assert_eq!(implicit.stride(), &[2, 1]);
    assert_eq!(explicit.stride(), &[2, 1]);
    assert_eq!(explicit_reshape.stride(), &[2, 1]);
    assert_eq!(explicit_col.shape(), &[2, 2]);
    assert_eq!(explicit_col.stride(), &[2, 1]);
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(explicit[[i, j]], implicit[[i, j]]);
            assert_eq!(explicit_reshape[[i, j]], implicit[[i, j]]);
            assert_eq!(explicit_col[[i, j]], implicit[[i, j]]);
        }
    }
    assert_eq!(explicit_col[[0, 1]], 40);

    println!("{:}", explicit);
    // output:
    // [[ 10 40]
    //  [ 30 80]]
    println!("{:}", explicit_col);
    // output:
    // [[ 10 40]
    //  [ 30 80]]
    // ANCHOR_END: bcast_explicit_01
}

#[test]
#[should_panic(expected = "Broadcasting failed.")]
fn example_bcast_error() {
    // ANCHOR: bcast_error_01
    let mut device = DeviceCpuSerial::default();
    device.set_default_order(ColMajor);

    // ColMajor aligns from the first axis, so the NumPy-style (2, 3) * (3,) fails.
    let a = rt::arange((6, &device)).into_shape([2, 3]);
    let v = rt::arange((3, &device));

    // The fallible function reports the failure as an error instead of panicking.
    let err = rt::mul_f(&a, &v).unwrap_err();
    assert!(format!("{err:?}").contains("InvalidLayout"));
    assert!(format!("{err:?}").contains("Broadcasting failed."));

    // The operator still panics on the same failure.
    let _ = &a * &v;
    // panics:
    // RSTSR Error: InvalidLayout(".../broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3")
    // ANCHOR_END: bcast_error_01
}

#[test]
fn example_bcast_stacked() {
    // ANCHOR: bcast_stacked_01
    let mut device = DeviceCpuSerial::default();
    device.set_default_order(RowMajor);

    // Stack two 2 x 3 matrices along a new leading axis.
    let m0 = rt::asarray((vec![0, 1, 2, 3, 4, 5], [2, 3].c(), &device));
    let m1 = m0.view() + 10;
    let stacked = rt::stack([&m0, &m1]);
    assert_eq!(stacked.shape(), &[2, 2, 3]);
    assert_eq!(stacked.stride(), &[6, 3, 1]);

    // The 2-D right-hand side has no batch axis, so it is broadcast over the stack.
    let rhs = rt::asarray((vec![1, 0, 0, 1, 1, 1], [3, 2].c(), &device));
    assert_eq!(rhs.shape(), &[3, 2]);
    let out = &stacked % &rhs;
    assert_eq!(out.shape(), &[2, 2, 2]);
    assert_eq!(out.stride(), &[4, 2, 1]);

    // Each block of the result equals the product of one stacked matrix with rhs.
    let expected0 = &m0 % &rhs;
    let expected1 = &m1 % &rhs;
    let block0: Vec<i32> = out.i(0).iter().copied().collect();
    let block1: Vec<i32> = out.i(1).iter().copied().collect();
    let expected0: Vec<i32> = expected0.view().iter().copied().collect();
    let expected1: Vec<i32> = expected1.view().iter().copied().collect();
    assert_eq!(block0, expected0);
    assert_eq!(block1, expected1);

    println!("{:?}", out.layout());
    // output:
    // 3-Dim (dyn), contiguous: Cc
    // shape: [2, 2, 2], stride: [4, 2, 1], offset: 0
    println!("{:2}", out);
    // output:
    // [[[  2  3]
    //   [  8  9]]
    //
    //  [[ 22 23]
    //   [ 28 29]]]
    // ANCHOR_END: bcast_stacked_01
}

#[test]
fn example_bcast_dedicated() {
    // ANCHOR: bcast_dedicated_01
    let mut device = DeviceCpuSerial::default();
    device.set_default_order(RowMajor);

    // Both operands carry a batch axis: two 2 x 3 matrices times two 3 x 2 matrices.
    let a: Tensor<i32, _> = rt::arange((12, &device)).into_shape([2, 2, 3]);
    let b: Tensor<i32, _> = rt::arange((12, &device)).into_shape([2, 3, 2]);

    // Dedicated: `rt::matmul` multiplies each batch pair independently.
    let out = rt::matmul(&a, &b);
    assert_eq!(out.shape(), &[2, 2, 2]);
    assert_eq!(out.stride(), &[4, 2, 1]);

    // Element loop: the same products written out index by index.
    let mut manual: Tensor<i32, _> = rt::zeros(([2, 2, 2], &device));
    for t in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let mut sum = 0;
                for k in 0..3 {
                    sum += a[[t, i, k]] * b[[t, k, j]];
                }
                manual[[t, i, j]] = sum;
                assert_eq!(out[[t, i, j]], sum);
            }
        }
    }
    let out_vals: Vec<i32> = out.view().iter().copied().collect();
    let loop_vals: Vec<i32> = manual.view().iter().copied().collect();
    assert_eq!(out_vals, loop_vals);

    println!("{:3}", out);
    // output:
    // [[[  10  13]
    //   [  28  40]]
    //
    //  [[ 172 193]
    //   [ 244 274]]]
    // ANCHOR_END: bcast_dedicated_01
}
