use rstsr_core::prelude::*;

#[test]
fn example_index_by_num() {
    // ANCHOR: example_index_by_num_01
    // generate 3-D tensor A_ijk
    let a = rt::arange(24).into_shape([4, 3, 2]);
    println!("{:}", a);

    // B_jk = A_ijk where i = 2
    let b = a.slice(2); // equivalently `a.i(2)`
    println!("{:}", b);
    // output:
    // [[ 12 13]
    //  [ 14 15]
    //  [ 16 17]]
    // ANCHOR_END: example_index_by_num_01

    // ANCHOR: example_index_by_num_02
    // C_k = A_ijk where i = 2, j = 0
    // surely, `a.slice(2).slice(0)` works, but we can use `a.slice([2, 0])` instead
    let c = a.slice([2, 0]);
    println!("{:}", c);
    // output: [ 12 13]
    // ANCHOR_END: example_index_by_num_02

    // ANCHOR: example_index_by_num_03
    // D_jk = A_ijk where i = -1 = 3 (negative index from the end)
    let d = a.slice(-1);
    println!("{:}", d);
    // output:
    // [[ 18 19]
    //  [ 20 21]
    //  [ 22 23]]
    // ANCHOR_END: example_index_by_num_03
}

#[test]
fn example_index_by_range() {
    // ANCHOR: example_index_by_range_01
    // generate 3-D tensor A_ijk
    let a = rt::arange(24).into_shape([4, 3, 2]);
    println!("{:}", a);

    // B_ijk = A_ijk where 1 <= i < 3
    let b = a.slice(1..3); // equivalently `a.i(1..3)`
    println!("{:}", b);
    // output:
    // [[[ 6  7]
    //   [ 8  9]
    //   [10 11]]
    //
    //  [[12 13]
    //   [14 15]
    //   [16 17]]]
    // ANCHOR_END: example_index_by_range_01

    // ANCHOR: example_index_by_range_02
    // C_ijk = A_ijk where 1 <= i < 3, 0 <= j < 2
    let c = a.slice([1..3, 0..2]);
    println!("{:}", c);
    // output:
    // [[[ 6  7]
    //   [ 8  9]]
    //
    //  [[12 13]
    //   [14 15]]]
    // ANCHOR_END: example_index_by_range_02

    // ANCHOR: example_index_by_range_03
    let a = rt::arange(24);
    // D_i = A_i where i = -5..-2 = 19..22 (negative index from the end given 24 elements)
    let d = a.slice(-5..-2);
    println!("{:}", d);
    // output: [ 19 20 21]
    // ANCHOR_END: example_index_by_range_03

    // ANCHOR: example_index_by_range_04
    let a = rt::arange(24);
    // D_i = A_i where i = -5.. or 19..
    let d = a.slice(-5..);
    println!("{:}", d);
    // output: [ 19 20 21 22 23]
    // ANCHOR_END: example_index_by_range_04

    // ANCHOR: example_index_by_range_05
    let a = rt::arange(24).into_shape([4, 3, 2]);
    let b = a.slice((.., 1..3, ..2)); // equivalently `a.slice(s![.., 1..3, ..2])`
    println!("{:}", b);
    // output:
    // [[[ 2 3]
    //   [ 4 5]]
    //
    //  [[ 8 9]
    //   [ 10 11]]
    //
    //  [[ 14 15]
    //   [ 16 17]]
    //
    //  [[ 20 21]
    //   [ 22 23]]]
    // ANCHOR_END: example_index_by_range_05
}

#[test]
fn example_slice_with_strides() {
    // ANCHOR: example_slice_with_strides_01
    let a = rt::arange(24);

    // first 5 elements
    let b = a.slice(slice!(5));
    println!("{:}", b);
    // output: [ 0 1 2 3 4]

    // elements from 5 to -9 (resembles 15 for the given 24 elements)
    let b = a.slice(slice!(5, -9));
    println!("{:}", b);
    // output: [ 5 6 7 ... 12 13 14]

    // elements from 5 to -9 with step 2
    let b = a.slice(slice!(5, -9, 2));
    println!("{:}", b);
    // output: [ 5 7 9 11 13]

    // reversed step 2
    let b = a.slice(slice!(-9, 5, -2));
    println!("{:}", b);
    // output: [ 15 13 11 9 7]
    // ANCHOR_END: example_slice_with_strides_01

    // ANCHOR: example_slice_with_strides_02
    let b = a.slice(slice!(None, 9, Some(2)));
    println!("{:}", b);
    // output: [ 0 2 4 6 8]
    // ANCHOR_END: example_slice_with_strides_02
}

#[test]
fn example_insert_axes() {
    // ANCHOR: example_insert_axes_01
    let a = rt::arange(24).into_shape([4, 3, 2]);

    // insert new axis at the beginning
    let b = a.slice(NewAxis);
    println!("{:?}", b.layout());
    // output: shape: [1, 4, 3, 2], stride: [6, 6, 2, 1], offset: 0

    // using `None` is equivalent to `NewAxis`
    let b = a.slice(None);
    println!("{:?}", b.layout());
    // output: shape: [1, 4, 3, 2], stride: [6, 6, 2, 1], offset: 0

    // insert new axis at the second position
    let b = a.slice((.., None));
    println!("{:?}", b.layout());
    // output: shape: [4, 1, 3, 2], stride: [6, 2, 2, 1], offset: 0
    // ANCHOR_END: example_insert_axes_01
}

#[test]
#[should_panic]
fn example_insert_axes_panic() {
    // ANCHOR: example_insert_axes_02
    let a = rt::arange(24).into_shape([4, 3, 2]);

    // insert new axis at the beginning
    let b = a.slice(Some(2));
    println!("{:?}", b.layout());
    // panic: Option<T> should not be used in Indexer.
    // ANCHOR_END: example_insert_axes_02
}

#[test]
fn example_ellipsis() {
    // ANCHOR: example_ellipsis_01
    let a = rt::arange(24).into_shape([4, 3, 2]);

    // using ellipsis to select index from last dimension
    // equivallently to `a.slice((.., .., 0))` for 3-D tensor
    // same to numpy's `a[..., 0]`
    let b = a.slice((Ellipsis, 0));
    println!("{:2}", b);
    // output:
    // [[  0  2  4]
    //  [  6  8 10]
    //  [ 12 14 16]
    //  [ 18 20 22]]
    // ANCHOR_END: example_ellipsis_01
}

#[test]
fn example_mixed_indexing() {
    // ANCHOR: example_mixed_indexing
    let a: Tensor<f64> = rt::zeros([6, 7, 5, 9, 8]);

    // mixed indexing
    let b = a.slice((slice!(-2, 1, -1), None, None, Ellipsis, 1, ..-2));
    println!("{:?}", b.layout());
    // output: shape: [3, 1, 1, 7, 5, 6], stride: [-2520, 360, 360, 360, 72, 1], offset: 10088
    // ANCHOR_END: example_mixed_indexing
}

#[test]
fn example_elementwise_safe() {
    // ANCHOR: example_elementwise_safe
    let a = rt::arange(24).into_shape([4, 3, 2]);

    let val = a[[2, 2, 1]];
    println!("{:}", val);
    // output: 17

    println!("{:}", std::any::type_name_of_val(&val));
    // output: i32
    // ANCHOR_END: example_elementwise_safe

    // ANCHOR: example_elementwise_by_tensor_index
    let view = a.slice((2, 2, 1));
    println!("{:}", view);
    // output: 17

    // it seems to be a value, but actually it is a tensor view
    println!("{:?}", view);
    // output:
    // === Debug Tensor Print ===
    // 17
    // DeviceFaer { base: DeviceCpuRayon { num_threads: 0 } }
    // 0-Dim (dyn), contiguous: CcFf
    // shape: [], stride: [], offset: 17
    // ==========================
    // ANCHOR_END: example_elementwise_by_tensor_index
}

#[test]
#[should_panic]
fn example_elementwise_safe_panic() {
    // ANCHOR: example_elementwise_safe_panic
    let a = rt::arange(24).into_shape([4, 3, 2]);

    let val = a[[2, 2, 3]];
    println!("{:}", val);
    // panic: Error::ValueOutOfRange : "idx" = 3 not match to pattern 0..(shp as isize) = 0..2
    // ANCHOR_END: example_elementwise_safe_panic
}

#[test]
fn example_elementwise_unchecked() {
    // ANCHOR: example_elementwise_unchecked
    let a = rt::arange(24).into_shape([4, 3, 2]);

    let val = unsafe { a.index_uncheck([2, 2, 1]) };
    println!("{:}", val);
    // output: 17
    // ANCHOR_END: example_elementwise_unchecked
}

#[test]
fn example_elementwise_unchecked_not_desired() {
    // ANCHOR: example_elementwise_unchecked_not_desired
    let a = rt::arange(24).into_shape([4, 3, 2]);

    let val = unsafe { a.index_uncheck([2, 2, 3]) };
    println!("{:}", val);
    // output: 19
    // not desired: last dimension index 3 is out of bound
    // ANCHOR_END: example_elementwise_unchecked_not_desired
}

#[test]
fn example_adv_index_gather() {
    // ANCHOR: adv_index_gather_01
    let a = rt::arange(24).into_shape([4, 3, 2]);
    // one isize index tensor on axis 0 and one host list on axis 1
    let i: Tensor<isize, DeviceFaer, IxD> = rt::asarray(vec![3_isize, 1]);
    let b: TensorCow<'_, i32, DeviceFaer, IxD> = rt::array_index(&a, (&i, [2, 0]));
    assert_eq!(b.shape(), &[2, 2]);
    assert!(b.is_owned());
    assert_ne!(a.raw().as_ptr(), b.raw().as_ptr());
    assert_eq!(a.shape(), &[4, 3, 2]);
    assert_eq!(a.to_shape([-1]).to_vec(), (0..24).collect::<Vec<_>>());
    println!("{:?}", b.shape());
    println!("{:}", b);
    // output:
    // [2, 2]
    // [[ 22 23]
    //  [ 6 7]]
    // ANCHOR_END: adv_index_gather_01
}

#[test]
fn example_adv_index_mixed() {
    // ANCHOR: adv_index_mixed_01
    let a = rt::arange(36).into_shape([4, 3, 3]);
    // shapes [2, 1] and [1, 3] broadcast to [2, 3]
    let i: Tensor<isize, DeviceFaer, IxD> = rt::asarray(vec![0_isize, 2]).into_shape([2, 1]);
    let j: Tensor<isize, DeviceFaer, IxD> = rt::asarray(vec![1_isize, 0, 2]).into_shape([1, 3]);
    // range 1..3 on axis 0; the broadcast block indexes axes 1 and 2
    let b = rt::array_index(&a, (1..3, &i, &j));
    assert_eq!(b.shape(), &[2, 2, 3]);
    assert_eq!(b.to_shape([-1]).to_vec(), vec![10, 9, 11, 16, 15, 17, 19, 18, 20, 25, 24, 26]);
    println!("{:?}", b.shape());
    println!("{:}", b);
    // output:
    // [2, 2, 3]
    // [[[ 10 9 11]
    //   [ 16 15 17]]
    //
    //  [[ 19 18 20]
    //   [ 25 24 26]]]
    // ANCHOR_END: adv_index_mixed_01
}

#[test]
fn example_adv_index_bool() {
    // ANCHOR: adv_index_bool_01
    let x = rt::arange(12).into_shape([3, 4]);
    // a 1-D mask keeps the rows where it is true
    let rows = rt::tensor_from_nested!([true, false, true]);
    let selected_rows = rt::array_index(&x, &rows);
    assert_eq!(selected_rows.shape(), &[2, 4]);
    assert_eq!(selected_rows.to_shape([-1]).to_vec(), vec![0, 1, 2, 3, 8, 9, 10, 11]);
    // a 2-D mask consumes both axes and adds one count dimension
    let mask =
        rt::tensor_from_nested!(
            [[true, false, true, false], [false, false, false, true], [false, false, true, false],]
        );
    let flat = rt::array_index(&x, &mask);
    assert_eq!(flat.shape(), &[4]);
    assert_eq!(flat.to_vec(), vec![0, 2, 7, 10]);
    // mask_select selects the same positions directly
    let direct = rt::mask_select(&x, &mask);
    assert_eq!(direct.shape(), &[4]);
    assert_eq!(direct.to_vec(), vec![0, 2, 7, 10]);
    println!("{:?}", selected_rows.shape());
    println!("{:}", selected_rows);
    println!("{:?}", flat.shape());
    println!("{:}", flat);
    // output:
    // [2, 4]
    // [[ 0 1 2 3]
    //  [ 8 9 10 11]]
    // [4]
    // [ 0 2 7 10]
    // ANCHOR_END: adv_index_bool_01
}

#[test]
fn example_adv_index_assign() {
    // ANCHOR: adv_index_assign_01
    let mut a = rt::arange(12).into_shape([3, 4]);
    // write 10 and 20 at the zipped positions (0, 1) and (2, 3)
    let values = rt::tensor_from_nested!([10, 20]);
    rt::array_index_assign(&mut a, ([0, 2], [1, 3]), &values);
    assert_eq!(a.shape(), &[3, 4]);
    assert_eq!(a.to_shape([-1]).to_vec(), vec![0, 10, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20]);
    println!("{:}", a);
    // output:
    // [[ 0 10 2 3]
    //  [ 4 5 6 7]
    //  [ 8 9 10 20]]
    // ANCHOR_END: adv_index_assign_01
}

#[test]
fn example_adv_index_order() {
    // ANCHOR: adv_index_order_01
    let mut dev_row = DeviceFaer::default();
    dev_row.set_default_order(RowMajor);
    let mut dev_col = DeviceFaer::default();
    dev_col.set_default_order(ColMajor);

    // the same logical tensor x[i, j, k] = 12 i + 4 j + k on both devices
    let x_row = rt::arange((24, &dev_row)).into_shape([2, 3, 4]);
    let x_col = x_row.to_device(&dev_col);
    assert_eq!(x_row.device().default_order(), RowMajor);
    assert_eq!(x_col.device().default_order(), ColMajor);

    // the same two index arrays, separated by the slice "..": the run is displaced
    let rows = [1, 0];
    let cols = [3, 2];
    let out_row = rt::array_index(&x_row, (&rows, .., &cols));
    let out_col = rt::array_index(&x_col, (&rows, .., &cols));
    assert_eq!(out_row.shape(), &[2, 3]);
    assert_eq!(out_col.shape(), &[3, 2]);
    // RowMajor puts the broadcast block at the front: out[idx, j] = x[rows[idx], j, cols[idx]]
    assert_eq!(out_row[[0, 0]], 15);
    assert_eq!(out_row[[0, 1]], 19);
    assert_eq!(out_row[[0, 2]], 23);
    assert_eq!(out_row[[1, 0]], 2);
    assert_eq!(out_row[[1, 1]], 6);
    assert_eq!(out_row[[1, 2]], 10);
    // ColMajor moves it to the back: out[j, idx] = x[rows[idx], j, cols[idx]]
    assert_eq!(out_col[[0, 0]], 15);
    assert_eq!(out_col[[0, 1]], 2);
    assert_eq!(out_col[[1, 0]], 19);
    assert_eq!(out_col[[1, 1]], 6);
    assert_eq!(out_col[[2, 0]], 23);
    assert_eq!(out_col[[2, 1]], 10);
    println!("RowMajor: {:?}", out_row.shape());
    println!("{:}", out_row);
    println!("ColMajor: {:?}", out_col.shape());
    println!("{:}", out_col);
    // output:
    // RowMajor: [2, 3]
    // [[ 15 19 23]
    //  [ 2 6 10]]
    // ColMajor: [3, 2]
    // [[ 15 2]
    //  [ 19 6]
    //  [ 23 10]]
    // ANCHOR_END: adv_index_order_01
}
