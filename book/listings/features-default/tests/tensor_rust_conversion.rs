use rstsr::prelude::*;

#[test]
fn example_from_vec_by_asarray() {
    // ANCHOR: example_from_vec_by_asarray
    let device = DeviceOpenBLAS::new(16);
    let vec = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = rt::asarray((vec, [2, 3], &device));
    println!("{tensor:8.4}");
    // output (row-major):
    // [[   1.0000   2.0000   3.0000]
    //  [   4.0000   5.0000   6.0000]]
    // output (col-major):
    // [[   1.0000   3.0000   5.0000]
    //  [   2.0000   4.0000   6.0000]]
    // ANCHOR_END: example_from_vec_by_asarray
}

#[test]
fn example_from_vec_by_scratch() {
    // ANCHOR: example_from_vec_by_scratch
    use rstsr_core::prelude_dev::*;

    // step 1: wrap vector into data representation
    let vec = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let data: DataOwned<Vec<f64>> = DataOwned::from(vec);

    // step 2: construct device
    let device: DeviceOpenBLAS = DeviceOpenBLAS::new(16);

    // step 3: construct storage that pinned to device
    let storage: Storage<DataOwned<Vec<f64>>, f64, DeviceOpenBLAS> = Storage::new(data, device);

    // step 4: construct layout (row-major case that last stride is 1)
    // this will give 2-D layout with dynamic shape
    // arguments: ([nrow, ncol], [stride_row, stride_col], offset)
    let layout = Layout::new(vec![2, 3], vec![3, 1], 0).unwrap();
    // if you insist to use static shape, you can use:
    // let layout = Layout::new([2, 3], [3, 1], 0).unwrap();

    // step 5: construct tensor
    let tensor = Tensor::new(storage, layout);

    println!("{tensor:8.4}");
    // output:
    // [[   1.0000   2.0000   3.0000]
    //  [   4.0000   5.0000   6.0000]]
    // ANCHOR_END: example_from_vec_by_scratch
}

#[test]
#[should_panic]
fn example_into_vec_by_into_vec_failed() {
    let device = DeviceOpenBLAS::new(16);
    let vec = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = rt::asarray((vec, [2, 3], &device));

    // ANCHOR: example_into_vec_by_into_vec_failed
    println!("{:?}", tensor.shape());
    // output: [2, 3]
    let vec = tensor.into_vec();
    println!("{:?}", vec);
    // ANCHOR_END: example_into_vec_by_into_vec_failed
}

#[test]
fn example_into_vec_by_into_vec() {
    // ANCHOR: example_into_vec_by_into_vec
    // create tensor
    let vec_raw = vec![1, 2, 3, 4, 5, 6];
    let ptr_raw = vec_raw.as_ptr();
    let tensor = rt::asarray(vec_raw);

    // convert tensor to vector
    let vec_out = tensor.into_vec();
    let ptr_out = vec_out.as_ptr();
    println!("{vec_out:?}");

    // data is moved and no copy occurs
    assert_eq!(ptr_raw, ptr_out);
    // ANCHOR_END: example_into_vec_by_into_vec

    // ANCHOR: example_into_vec_by_into_vec_cloned
    // create tensor with stride -1
    // by flip the tensor along the 0-th axis
    let vec_raw = vec![1, 2, 3, 4, 5, 6];
    let ptr_raw = vec_raw.as_ptr();
    let tensor = rt::asarray(vec_raw).into_flip(0);
    println!("{tensor:?}");
    // output: [6, 5, 4, 3, 2, 1]

    // convert tensor to vector
    let vec_out = tensor.into_vec();
    let ptr_out = vec_out.as_ptr();
    println!("{vec_out:?}");
    // output: [6, 5, 4, 3, 2, 1]

    // data is cloned, so this `into_vec` is expensive
    assert_ne!(ptr_raw, ptr_out);
    // ANCHOR_END: example_into_vec_by_into_vec_cloned
}

#[test]
fn example_into_vec_destruct() {
    // ANCHOR: example_into_vec_destruct
    // construct tensor by asarray
    let device = DeviceOpenBLAS::new(16);
    let vec = vec![1, 2, 3, 4, 5, 6];
    let tensor = rt::asarray((vec, [2, 3], &device));

    // step 1: tensor -> (storage, layout)
    let (storage, layout) = tensor.into_raw_parts();
    println!("{layout:?}");

    // step 2: storage -> (data, device)
    let (data, device) = storage.into_raw_parts();
    println!("{device:?}");

    // step 3: data -> raw, where DeviceOpenBLAS::Raw = Vec<T>
    let vec = data.into_raw();
    println!("{vec:?}");
    // output: [1, 2, 3, 4, 5, 6]
    // ANCHOR_END: example_into_vec_destruct
}

#[test]
fn example_into_vec_destruct_warn() {
    // ANCHOR: example_into_vec_destruct_warn
    let vec_raw = vec![1, 2, 3, 4, 5, 6];
    let ptr_raw = vec_raw.as_ptr();
    let tensor = rt::asarray(vec_raw).into_flip(0);

    // step 1: tensor -> (storage, layout)
    let (storage, layout) = tensor.into_raw_parts();
    println!("{layout:?}");
    // output:
    // 1-Dim (dyn), contiguous: Custom
    // shape: [6], stride: [-1], offset: 5

    // step 2: storage -> (data, device)
    let (data, device) = storage.into_raw_parts();
    println!("{device:?}");

    // step 3: data -> raw, where DeviceOpenBLAS::Raw = Vec<T>
    // in this way, original `vec` will be returned
    let vec_out = data.into_raw();
    let ptr_out = vec_out.as_ptr();
    assert_eq!(ptr_raw, ptr_out);
    println!("{vec_out:?}");
    // output: [1, 2, 3, 4, 5, 6]

    // please note that, `tensor.into_vec` will give
    // output: [6, 5, 4, 3, 2, 1]
    // ANCHOR_END: example_into_vec_destruct_warn
}

#[test]
fn example_from_ref_by_asarray() {
    // ANCHOR: example_from_ref_by_asarray
    let device = DeviceOpenBLAS::new(16);
    let vec = vec![1, 2, 3, 4, 5, 6];
    let tensor = rt::asarray((&vec, [2, 3], &device));
    println!("{tensor}");
    // output (row-major):
    // [[ 1 2 3]
    //  [ 4 5 6]]
    // output (col-major):
    // [[ 1 3 5]
    //  [ 2 4 6]]
    // ANCHOR_END: example_from_ref_by_asarray
}

#[test]
fn example_from_ref_by_scratch() {
    // ANCHOR: example_from_ref_by_scratch
    use rstsr_core::prelude_dev::*;
    use std::mem::ManuallyDrop;

    let vec = vec![1, 2, 3, 4, 5, 6];
    let vec_ref: &[usize] = &vec;

    // step 1: wrap reference into data representation
    // this uses `ManuallyDrop` to avoid double free
    let vec_manual_drop: ManuallyDrop<Vec<usize>> =
        ManuallyDrop::new(unsafe { Vec::from_raw_parts(vec_ref.as_ptr() as *mut _, vec_ref.len(), vec_ref.len()) });
    let data: DataRef<Vec<usize>> = DataRef::ManuallyDropOwned(vec_manual_drop);

    // step 2: construct device
    let device: DeviceOpenBLAS = DeviceOpenBLAS::new(16);

    // step 3: construct storage that pinned to device
    let storage: Storage<DataRef<Vec<usize>>, usize, DeviceOpenBLAS> = Storage::new(data, device);

    // step 4: construct layout (row-major case that last stride is 1)
    // this will give 2-D layout with dynamic shape
    // arguments: ([nrow, ncol], [stride_row, stride_col], offset)
    let layout = Layout::new(vec![2, 3], vec![3, 1], 0).unwrap();
    // if you insist to use static shape, you can use:
    // let layout = Layout::new([2, 3], [3, 1], 0).unwrap();

    // step 5: construct tensor
    let tensor = TensorView::new(storage, layout);

    println!("{tensor}");
    // output:
    // [[ 1 2 3]
    //  [ 4 5 6]]
    // ANCHOR_END: example_from_ref_by_scratch
}

#[test]
fn example_to_ref_by_raw() {
    // ANCHOR: example_to_ref_by_raw
    let vec = vec![1, 2, 3, 4, 5, 6];
    let tensor = rt::asarray((vec, [2, 3]));
    println!("{tensor}");
    // output (row-major):
    // [[ 1 2 3]
    //  [ 4 5 6]]

    let slc: &Vec<usize> = tensor.raw();
    println!("{slc:?}");
    // output: [1, 2, 3, 4, 5, 6]
    // ANCHOR_END: example_to_ref_by_raw
}

#[test]
fn example_raw_error_usage() {
    // ANCHOR: example_raw_error_usage_1
    // prepare tensor
    let vec: Vec<f64> = vec![1.0, 0.5, 2.0, 0.5, 5.0, 1.5, 2.0, 1.5, 8.0];
    let device = DeviceFaer::default();
    let tensor = rt::asarray((vec.clone(), [3, 3].f(), &device));
    println!("{tensor:8.4}");
    // output:
    // [[   1.0000   0.5000   2.0000]
    //  [   0.5000   5.0000   1.5000]
    //  [   2.0000   1.5000   8.0000]]
    // ANCHOR_END: example_raw_error_usage_1

    // ANCHOR: example_raw_error_usage_2
    // standard way to perform Cholesky by RSTSR
    let sub_mat = tensor.i((1..3, 1..3));
    // [[   5.0000   1.5000]
    //  [   1.5000   8.0000]]
    let sub_chol = rt::linalg::cholesky((&sub_mat, Lower));
    println!("{sub_chol:8.4}");
    // [[   2.2361   0.0000]
    //  [   0.6708   2.7477]]
    // ANCHOR_END: example_raw_error_usage_2

    // ANCHOR: example_raw_error_usage_3
    // wrong way to perform Cholesky by LAPACK
    let mut tensor = rt::asarray((vec.clone(), [3, 3].f(), &device));
    let mut sub_mat = tensor.i_mut((1..3, 1..3));
    let mut info = 0;
    unsafe { lapack::dpotrf(b'L', 2, sub_mat.raw_mut(), 3, &mut info) };
    println!("{sub_mat:8.4}");
    // This is not what we want! The `sub_mat.raw_mut()` points to 1.0 instead of 5.0!
    // It actually diagonalizes tensor[0:2, 0:2] instead of tensor[1:3, 1:3]!
    // [[   2.1794   1.5000]
    //  [   1.5000   8.0000]]
    // ANCHOR_END: example_raw_error_usage_3
    assert_eq!(info, 0);

    // ANCHOR: example_raw_error_usage_4
    // correct way to perform Cholesky by LAPACK
    let mut tensor = rt::asarray((vec.clone(), [3, 3].f(), &device));
    let mut sub_mat = tensor.i_mut((1..3, 1..3));
    let offset = sub_mat.offset(); // offset is 4
    let mut info = 0;
    // notice that we need to add offset to the pointer
    unsafe { lapack::dpotrf(b'L', 2, &mut sub_mat.raw_mut()[offset..], 3, &mut info) };
    println!("{sub_mat:8.4}");
    // [[   2.2361   1.5000]    upper-triangular does not matter
    //  [   0.6708   2.7477]]
    // ANCHOR_END: example_raw_error_usage_4
    assert_eq!(info, 0);
}

#[test]
fn example_rstsr_faer_conversion() {
    // ANCHOR: example_rstsr_faer_conversion
    let vec: Vec<i32> = vec![1, 2, 3, 4, 5, 6];
    let device = DeviceFaer::default();
    let tensor = rt::asarray((vec, [2, 3], &device));
    println!("{tensor}");
    // [[ 1 2 3]
    //  [ 4 5 6]]

    // convert to faer tensor
    use faer_ext::IntoFaer;
    let faer_tensor = tensor.view().into_dim::<Ix2>().into_faer();
    println!("{faer_tensor:?}");
    // [
    // [1, 2, 3],
    // [4, 5, 6],
    // ]

    // convert back to rstsr tensor
    use rstsr_core::tensor::ext_conversion::IntoRSTSR;
    let rstsr_tensor = faer_tensor.into_rstsr();
    println!("{rstsr_tensor}");
    // [[ 1 2 3]
    //  [ 4 5 6]]
    // ANCHOR_END: example_rstsr_faer_conversion
}

#[test]
fn example_raw_storage() {
    // ANCHOR: raw_storage_01
    // Row-major storage is [1, 2, 3, 4, 5, 6]; transpose changes shape and strides only.
    let mut tensor = rt::asarray((vec![1, 2, 3, 4, 5, 6], [2, 3].c())).into_transpose([1, 0]);
    assert_eq!(tensor.shape(), &[3, 2]);
    assert_eq!(tensor.stride().as_slice(), &[1, 3]);
    assert_eq!(tensor.offset(), 0);

    // Logical element order follows shape and strides, not address order.
    let logical = [tensor[[0, 0]], tensor[[0, 1]], tensor[[1, 0]], tensor[[1, 1]], tensor[[2, 0]], tensor[[2, 1]]];
    assert_eq!(logical, [1, 4, 2, 5, 3, 6]);

    // raw, a view's data().as_slice_ref(), and as_ptr() expose the backing storage, without a gather.
    let raw_before = tensor.raw().clone();
    let data_slice_before = tensor.view().data().as_slice_ref().to_vec();
    assert_eq!(tensor.raw(), &vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(data_slice_before, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(tensor.as_ptr(), tensor.raw().as_ptr());
    // Logical (0, 1) is 4, stored at stride[1] = 3 from the base pointer.
    assert_eq!(unsafe { *tensor.as_ptr().add(tensor.stride()[1] as usize) }, 4);

    // A slice keeps the same storage and only moves the starting offset.
    let offset_logical = {
        let offset_view = tensor.i((1..3, 0..2));
        assert_eq!(offset_view.shape(), &[2, 2]);
        assert_eq!(offset_view.stride().as_slice(), &[1, 3]);
        assert_eq!(offset_view.offset(), 1);
        assert_eq!(offset_view.as_ptr(), unsafe { tensor.raw().as_ptr().add(1) });
        assert_eq!(offset_view.raw(), &vec![1, 2, 3, 4, 5, 6]);
        [offset_view[[0, 0]], offset_view[[0, 1]], offset_view[[1, 0]], offset_view[[1, 1]]]
    };
    assert_eq!(offset_logical, [2, 5, 3, 6]);

    // raw_mut writes address order: storage index 1 is logical element (1, 0).
    tensor.raw_mut()[1] = 20;
    assert_eq!(tensor[[1, 0]], 20);
    assert_eq!(tensor[[0, 1]], 4);
    assert_eq!(tensor.raw(), &vec![1, 20, 3, 4, 5, 6]);

    println!("logical order = {logical:?}");
    println!("offset view logical = {offset_logical:?}");
    println!("raw before = {raw_before:?}");
    println!("data slice before = {data_slice_before:?}");
    println!("{tensor}");
    println!("raw after = {:?}", tensor.raw());
    // output:
    // logical order = [1, 4, 2, 5, 3, 6]
    // offset view logical = [2, 5, 3, 6]
    // raw before = [1, 2, 3, 4, 5, 6]
    // data slice before = [1, 2, 3, 4, 5, 6]
    // [[ 1 4]
    //  [ 20 5]
    //  [ 3 6]]
    // raw after = [1, 20, 3, 4, 5, 6]
    // ANCHOR_END: raw_storage_01
}

#[test]
fn example_raw_select() {
    // ANCHOR: raw_select_01
    // Transposed tensor: logical order [1, 4, 2, 5, 3, 6], storage order [1, 2, 3, 4, 5, 6].
    let transposed = rt::asarray((vec![1, 2, 3, 4, 5, 6], [2, 3].c())).into_transpose([1, 0]);

    // Element access resolves logical indices through the layout.
    let elem = transposed[[0, 1]];
    assert_eq!(elem, 4);
    assert_eq!(transposed[[2, 0]], 3);

    // Iterators visit logical elements in the requested traversal order.
    let by_iter: Vec<i32> = transposed.view().iter_with_order(TensorIterOrder::C).cloned().collect();
    assert_eq!(by_iter, vec![1, 4, 2, 5, 3, 6]);

    // to_vec (borrow) and into_vec (consume) gather a 1-D tensor in logical order.
    let flipped = rt::asarray(vec![1, 2, 3, 4, 5, 6]).into_flip(0);
    assert_eq!(flipped.stride().as_slice(), &[-1]);
    assert_eq!(flipped.offset(), 5);
    let by_to_vec = flipped.to_vec();
    assert_eq!(by_to_vec, vec![6, 5, 4, 3, 2, 1]);
    let by_into_vec = flipped.into_vec();
    assert_eq!(by_into_vec, vec![6, 5, 4, 3, 2, 1]);

    // Raw access exposes storage order, not logical order.
    assert_eq!(transposed.raw(), &vec![1, 2, 3, 4, 5, 6]);

    println!("element [0, 1] = {elem}");
    println!("iterator (C order) = {by_iter:?}");
    println!("to_vec = {by_to_vec:?}");
    println!("into_vec = {by_into_vec:?}");
    println!("raw = {:?}", transposed.raw());
    // output:
    // element [0, 1] = 4
    // iterator (C order) = [1, 4, 2, 5, 3, 6]
    // to_vec = [6, 5, 4, 3, 2, 1]
    // into_vec = [6, 5, 4, 3, 2, 1]
    // raw = [1, 2, 3, 4, 5, 6]
    // ANCHOR_END: raw_select_01
}

#[test]
fn example_raw_ffi_check() {
    // ANCHOR: raw_ffi_check_01
    // Column-major 3x3 tensor: storage [1, 2, 3, 4, 5, 6, 7, 8, 9].
    let parent = rt::asarray((vec![1, 2, 3, 4, 5, 6, 7, 8, 9], [3, 3].f()));
    assert!(parent.f_contig());
    assert!(!parent.c_contig());
    assert_eq!(parent.offset(), 0);
    assert_eq!(parent.raw().len(), 9);
    assert_eq!(parent.as_ptr(), parent.raw().as_ptr());

    // Column slice: contiguous in F order, but with a nonzero offset.
    let cols = parent.i((.., 1..3));
    assert_eq!(cols.shape(), &[3, 2]);
    assert_eq!(cols.stride().as_slice(), &[1, 3]);
    assert!(cols.f_contig());
    assert!(!cols.c_contig());
    assert_eq!(cols.offset(), 3);
    assert_eq!(cols.size(), 6);
    assert_eq!(cols.offset() + cols.size(), cols.raw().len());
    assert_eq!(cols.as_ptr(), unsafe { parent.raw().as_ptr().add(3) });
    assert_eq!(cols[[0, 0]], 4);

    // Strided submatrix: neither C- nor F-contiguous, so pass the leading dimension.
    let sub = parent.i((1..3, 1..3));
    assert_eq!(sub.shape(), &[2, 2]);
    assert_eq!(sub.stride().as_slice(), &[1, 3]);
    assert!(!sub.f_contig());
    assert!(!sub.c_contig());
    assert_eq!(sub.offset(), 4);
    assert_eq!(sub.size(), 4);
    assert_eq!(sub.raw().len(), 9);
    let lda = sub.stride()[1] as usize;
    assert_eq!(lda, 3); // column lead is stride[1], not shape[0] = 2
    let last = sub.offset() + (sub.shape()[0] - 1) * (sub.stride()[0] as usize) + (sub.shape()[1] - 1) * lda;
    assert_eq!(last, 8);
    assert!(last < sub.raw().len());
    assert_eq!(sub.raw().len() - sub.offset(), 5); // span from the offset pointer
    assert_eq!(last + 1 - sub.offset(), 5);
    assert_eq!(sub.as_ptr(), unsafe { sub.raw().as_ptr().add(sub.offset()) });
    assert_eq!(sub[[1, 1]], 9);

    // When the callee requires a packed buffer, copy first and pass the new base pointer.
    let packed = sub.to_contig(ColMajor);
    assert!(packed.f_contig());
    assert_eq!(packed.stride().as_slice(), &[1, 2]);
    assert_eq!(packed.offset(), 0);
    assert_eq!(packed.size(), 4);
    assert_eq!(packed.raw().len(), 4);
    assert_eq!(packed.as_ptr(), packed.raw().as_ptr());
    assert_eq!(packed[[1, 1]], 9);

    println!(
        "parent: f_contig={}, c_contig={}, offset={}, raw_len={}",
        parent.f_contig(),
        parent.c_contig(),
        parent.offset(),
        parent.raw().len()
    );
    println!(
        "cols: f_contig={}, c_contig={}, offset={}, size={}, raw_len={}",
        cols.f_contig(),
        cols.c_contig(),
        cols.offset(),
        cols.size(),
        cols.raw().len()
    );
    println!(
        "sub: f_contig={}, c_contig={}, offset={}, stride={:?}, lda={}, last={}",
        sub.f_contig(),
        sub.c_contig(),
        sub.offset(),
        sub.stride(),
        lda,
        last
    );
    println!(
        "packed: f_contig={}, offset={}, size={}, raw_len={}, stride={:?}",
        packed.f_contig(),
        packed.offset(),
        packed.size(),
        packed.raw().len(),
        packed.stride()
    );
    println!("sub = {sub}");
    println!("packed = {packed}");
    // output:
    // parent: f_contig=true, c_contig=false, offset=0, raw_len=9
    // cols: f_contig=true, c_contig=false, offset=3, size=6, raw_len=9
    // sub: f_contig=false, c_contig=false, offset=4, stride=[1, 3], lda=3, last=8
    // packed: f_contig=true, offset=0, size=4, raw_len=4, stride=[1, 2]
    // sub = [[ 5 8]
    //  [ 6 9]]
    // packed = [[ 5 8]
    //  [ 6 9]]
    // ANCHOR_END: raw_ffi_check_01
}

#[test]
fn example_raw_lifetime() {
    // ANCHOR: raw_lifetime_01
    use rstsr_core::prelude_dev::*;
    use std::mem::ManuallyDrop;

    // The fabricated Vec used by manual construction declares capacity == length.
    let vec = vec![1, 2, 3, 4, 5, 6];
    assert_eq!(vec.capacity(), vec.len());
    let source_ptr = vec.as_ptr();

    // asarray over a slice wraps the borrow in ManuallyDrop and validates the layout.
    let view = rt::asarray((&vec[..], [2, 3].c()));
    assert!(view.data().is_manually_drop_owned());
    assert!(!view.data().is_true_ref());
    assert!(view.data().try_as_true_ref().is_none());
    assert_eq!(view.data().as_slice_ref().as_ptr(), source_ptr);
    assert_eq!(view.raw().as_ptr(), source_ptr);
    assert_eq!(view.shape(), &[2, 3]);
    let fabricated = view.data().is_manually_drop_owned();
    let true_ref_view = view.data().is_true_ref();

    // as_slice_ref returns `&'a [T]` tied to the owner borrow, not to the view value.
    let slice: &[i32] = {
        let short_view = rt::asarray(&vec[..]);
        short_view.data().as_slice_ref()
    };
    assert_eq!(slice, &vec[..]);
    assert_eq!(slice.as_ptr(), source_ptr);

    // Required: the owner outlives 'a and stays unmutated; ManuallyDropOwned is never freed,
    // and as_slice_ref only re-derives pointer/length (no ownership transfer).
    // Manual construction pairs DataRef::from_manually_drop with the checked constructor.
    let data: DataRef<Vec<i32>> = DataRef::from_manually_drop(ManuallyDrop::new(unsafe {
        Vec::from_raw_parts(source_ptr as *mut i32, vec.len(), vec.len())
    }));
    let storage = Storage::new(data, DeviceCpu::default());
    let manual = TensorView::new(storage, Layout::new([2, 3], [3, 1], 0).unwrap());
    assert!(manual.data().is_manually_drop_owned());
    assert_eq!(manual.raw().as_ptr(), source_ptr);
    assert_eq!(manual[[1, 2]], 6);

    // new_f checks layout bounds; new_unchecked skips them and is unsound unless the caller
    // proves the same invariants.
    let bad_layout = Layout::new([2, 3], [3, 1], 3).unwrap();
    let (storage, _layout) = view.into_raw_parts();
    let bad_rejected = TensorView::new_f(storage, bad_layout).is_err();
    assert!(bad_rejected);

    // Copying out of the fabricated view clones; it never steals or frees the buffer.
    let copy = manual.to_owned();
    let copy_independent = copy.raw().as_ptr() != source_ptr;
    assert!(copy_independent);
    assert_eq!(copy.raw(), &vec);
    assert_eq!(copy.shape(), &[2, 3]);
    drop(manual);
    drop(copy);

    // A view of an owned tensor is the TrueRef variant, not a fabricated Vec.
    let owned = rt::asarray((vec![10, 20, 30, 40, 50, 60], [2, 3].c()));
    let borrowed = owned.view();
    assert!(borrowed.data().is_true_ref());
    assert!(borrowed.data().try_as_true_ref().is_some());
    assert_eq!(borrowed.data().as_slice_ref().as_ptr(), owned.raw().as_ptr());
    assert_eq!(borrowed[[1, 2]], 60);
    let owned_true_ref = borrowed.data().is_true_ref();
    let owned_same_pointer = borrowed.data().as_slice_ref().as_ptr() == owned.raw().as_ptr();
    let owned_raw = owned.raw().clone();
    drop(borrowed);

    // The source buffer must outlive every view and remain untouched; using a view after
    // the owner is dropped or reallocated is unsound.
    assert_eq!(vec, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(vec.as_ptr(), source_ptr);

    println!("slice view: fabricated={fabricated}, true_ref={true_ref_view}");
    println!("as_slice_ref slice = {slice:?}");
    println!("out-of-bounds layout rejected = {bad_rejected}");
    println!("owned copy pointer differs = {copy_independent}");
    println!("owned view: true_ref={owned_true_ref}, same_pointer={owned_same_pointer}");
    println!("owned raw = {owned_raw:?}");
    println!("source after drops = {vec:?}");
    // output:
    // slice view: fabricated=true, true_ref=false
    // as_slice_ref slice = [1, 2, 3, 4, 5, 6]
    // out-of-bounds layout rejected = true
    // owned copy pointer differs = true
    // owned view: true_ref=true, same_pointer=true
    // owned raw = [10, 20, 30, 40, 50, 60]
    // source after drops = [1, 2, 3, 4, 5, 6]
    // ANCHOR_END: raw_lifetime_01
}
