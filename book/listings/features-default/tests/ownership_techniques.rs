use rstsr::prelude::*;

#[test]
fn example_view_only() {
    // ANCHOR: own_view_only_01
    let a = rt::arange(12).into_shape([3, 4]);
    let base = a.as_ptr();

    // Transpose and swapaxes only permute (shape, stride) pairs over the same storage
    let t: TensorView<'_, i32> = a.transpose([1, 0]);
    let s: TensorView<'_, i32> = a.swapaxes(0, 1);
    assert_eq!(t.as_ptr(), base);
    assert_eq!(s.as_ptr(), base);
    assert_eq!(t.raw().as_ptr(), a.raw().as_ptr());
    assert_eq!(s.raw().as_ptr(), a.raw().as_ptr());
    assert_eq!(t.shape(), &[4, 3]);
    assert_eq!(t.stride(), &[1, 4]);
    assert_eq!(s.shape(), &[4, 3]);
    assert_eq!(s.stride(), &[1, 4]);

    // A 1-tuple indexes the first axis; this leading slice keeps the data pointer
    let rows: TensorView<'_, i32> = a.i((0..2,));
    assert_eq!(rows.as_ptr(), base);
    assert_eq!(rows.raw().as_ptr(), a.raw().as_ptr());
    assert_eq!(rows.shape(), &[2, 4]);
    assert_eq!(rows.stride(), &[4, 1]);

    // A trailing slice changes only the layout offset; the data pointer starts at [0, 2]
    let block: TensorView<'_, i32> = a.i((.., 2..4));
    assert_eq!(block.raw().as_ptr(), a.raw().as_ptr());
    assert_eq!(block.as_ptr(), a.i((0, 2)).as_ptr());
    assert_eq!(block.offset(), 2);
    assert_eq!(block.shape(), &[3, 2]);
    assert_eq!(block.stride(), &[4, 1]);

    assert_eq!(t.i((2, 2)).to_scalar(), 10);
    assert_eq!(rows.i((1, 3)).to_scalar(), 7);
    assert_eq!(block.i((2, 1)).to_scalar(), 11);

    println!("transpose: shape {:?}, stride {:?}", t.shape(), t.stride());
    // output: transpose: shape [4, 3], stride [1, 4]
    println!("swapaxes: stride {:?}", s.stride());
    // output: swapaxes: stride [1, 4]
    println!("rows: shape {:?}, stride {:?}", rows.shape(), rows.stride());
    // output: rows: shape [2, 4], stride [4, 1]
    println!("block: offset {}, stride {:?}", block.offset(), block.stride());
    // output: block: offset 2, stride [4, 1]
    println!("{}", t);
    // output: [[ 0 4 8]
    //  [ 1 5 9]
    //  [ 2 6 10]
    //  [ 3 7 11]]
    println!("{}", block);
    // output: [[ 2 3]
    //  [ 6 7]
    //  [ 10 11]]
    // ANCHOR_END: own_view_only_01
}

#[test]
fn example_shape_change() {
    // ANCHOR: own_shape_change_01
    // Owned and C-contiguous: into_shape moves the buffer, no copy
    let a: Tensor<i32> = rt::arange(12);
    let a_ptr = a.as_ptr();
    let a = a.into_shape([3, 4]);
    assert_eq!(a.as_ptr(), a_ptr);
    assert_eq!(a.shape(), &[3, 4]);
    assert_eq!(a.stride(), &[4, 1]);

    // Owned but transposed: the layout is not C-compatible with the new shape, so reshape copies
    let transposed = rt::arange(12).into_shape([3, 4]).into_transpose([1, 0]);
    let transposed_ptr = transposed.as_ptr();
    assert_eq!(transposed.shape(), &[4, 3]);
    assert_eq!(transposed.stride(), &[1, 4]);
    let copied: TensorCow<'_, i32> = transposed.reshape([2, 6]);
    assert!(copied.is_owned());
    assert_ne!(copied.as_ptr(), transposed_ptr);
    assert_eq!(copied.shape(), &[2, 6]);
    assert_eq!(copied.stride(), &[6, 1]);
    assert_eq!(copied.i((1, 5)).to_scalar(), 11);

    // change_shape on an owned tensor returns an owned Cow; into_owned moves it
    let b: Tensor<i32> = rt::arange(12);
    let b_ptr = b.as_ptr();
    let b = b.change_shape([3, 4]);
    assert!(b.is_owned());
    assert_eq!(b.as_ptr(), b_ptr);
    let b = b.into_owned();
    assert_eq!(b.as_ptr(), b_ptr);
    assert_eq!(b.i((2, 3)).to_scalar(), 11);

    println!("into_shape reuses buffer: {}", a.as_ptr() == a_ptr);
    // output: into_shape reuses buffer: true
    println!("transpose: shape {:?}, stride {:?}", transposed.shape(), transposed.stride());
    // output: transpose: shape [4, 3], stride [1, 4]
    println!("reshape copies: {}", copied.as_ptr() != transposed_ptr);
    // output: reshape copies: true
    println!("{}", copied);
    // output: [[ 0 4 8 1 5 9]
    //  [ 2 6 10 3 7 11]]
    println!("change_shape -> into_owned keeps buffer: {}", b.as_ptr() == b_ptr);
    // output: change_shape -> into_owned keeps buffer: true
    // ANCHOR_END: own_shape_change_01
}

#[test]
fn example_allocating() {
    // ANCHOR: own_allocating_01
    let a = rt::arange(4);
    let b = rt::full(([4], 9));
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    // Joining and arithmetic write fresh buffers; the inputs are only read
    let stacked: Tensor<i32> = rt::stack([&a, &b]);
    assert_ne!(stacked.as_ptr(), a_ptr);
    assert_ne!(stacked.as_ptr(), b_ptr);
    assert_eq!(stacked.shape(), &[2, 4]);
    assert_eq!(stacked.stride(), &[4, 1]);
    assert_eq!(stacked.i((1, 2)).to_scalar(), 9);

    let m = rt::arange(6).into_shape([2, 3]);
    let n = rt::full(([2, 2], 9));
    let m_ptr = m.as_ptr();
    let n_ptr = n.as_ptr();
    let joined: Tensor<i32> = rt::concat(([&m, &n], 1));
    assert_ne!(joined.as_ptr(), m_ptr);
    assert_ne!(joined.as_ptr(), n_ptr);
    assert_eq!(joined.shape(), &[2, 5]);
    assert_eq!(joined.stride(), &[5, 1]);
    assert_eq!(joined.i((1, 4)).to_scalar(), 9);

    let sum: Tensor<i32> = &a + &b;
    assert_ne!(sum.as_ptr(), a_ptr);
    assert_ne!(sum.as_ptr(), b_ptr);
    assert_eq!(sum.to_vec(), vec![9, 10, 11, 12]);

    println!("stack: shape {:?}, stride {:?}", stacked.shape(), stacked.stride());
    // output: stack: shape [2, 4], stride [4, 1]
    println!("{}", stacked);
    // output: [[ 0 1 2 3]
    //  [ 9 9 9 9]]
    println!("concat: shape {:?}, stride {:?}", joined.shape(), joined.stride());
    // output: concat: shape [2, 5], stride [5, 1]
    println!("{}", joined);
    // output: [[ 0 1 2 9 9]
    //  [ 3 4 5 9 9]]
    println!("sum: {:?}", sum.to_vec());
    // output: sum: [9, 10, 11, 12]
    // ANCHOR_END: own_allocating_01
}

#[test]
fn example_kinds() {
    // ANCHOR: own_kinds_01
    // Tensor: owns its buffer; changing shape moves it
    let owned: Tensor<i32> = rt::arange(6);
    let owner_ptr = owned.as_ptr();
    let owned = owned.into_shape([2, 3]);
    assert_eq!(owned.as_ptr(), owner_ptr);
    assert_eq!(owned.shape(), &[2, 3]);

    // TensorView: borrows without copying; to_owned allocates a copy
    let view: TensorView<'_, i32> = owned.view();
    assert_eq!(view.as_ptr(), owner_ptr);
    let copy = view.to_owned();
    assert_ne!(copy.as_ptr(), owner_ptr);
    assert_eq!(copy.i((1, 2)).to_scalar(), 5);

    // TensorMut: exclusive write access through the owner's buffer
    let mut mutable: Tensor<i32> = rt::arange(4);
    let mutable_ptr = mutable.as_ptr();
    {
        let mut view_mut: TensorMut<'_, i32> = mutable.view_mut();
        assert_eq!(view_mut.as_ptr(), mutable_ptr);
        view_mut += 1;
    }
    assert_eq!(mutable.as_ptr(), mutable_ptr);
    assert_eq!(mutable.to_vec(), vec![1, 2, 3, 4]);

    // TensorCow: a compatible reshape borrows, an incompatible one copies
    let cow_ref: TensorCow<'_, i32> = owned.reshape([3, 2]);
    assert!(cow_ref.is_ref());
    assert_eq!(cow_ref.as_ptr(), owner_ptr);
    let transposed = rt::arange(6).into_shape([2, 3]).into_transpose([1, 0]);
    let transposed_ptr = transposed.as_ptr();
    let cow_owned: TensorCow<'_, i32> = transposed.reshape([2, 3]);
    assert!(cow_owned.is_owned());
    assert_ne!(cow_owned.as_ptr(), transposed_ptr);
    assert_eq!(cow_owned.i((1, 2)).to_scalar(), 5);

    println!("view shares buffer: {}", view.as_ptr() == owner_ptr);
    // output: view shares buffer: true
    println!("to_owned copies: {}", copy.as_ptr() != owner_ptr);
    // output: to_owned copies: true
    println!("in-place result: {:?}", mutable.to_vec());
    // output: in-place result: [1, 2, 3, 4]
    println!("cow from compatible shape is_ref: {}", cow_ref.is_ref());
    // output: cow from compatible shape is_ref: true
    println!("cow from incompatible shape is_owned: {}", cow_owned.is_owned());
    // output: cow from incompatible shape is_owned: true
    println!("{}", cow_owned);
    // output: [[ 0 3 1]
    //  [ 4 2 5]]
    // ANCHOR_END: own_kinds_01
}

#[test]
fn example_signature() {
    // ANCHOR: own_signature_01
    // Read-only helper: takes any view-like value by value, never an owned copy
    fn row_means(a: impl TensorViewAPI<Type = f64, Backend = DeviceCpu, Dim = IxD>) -> Tensor<f64> {
        rt::mean_axes(a, 1)
    }

    // In-place helper: takes a mutable view and writes through the owner's buffer
    fn bump_inplace(mut a: impl TensorViewMutAPI<Type = i32, Backend = DeviceCpu, Dim = IxD>) {
        let mut view = a.view_mut();
        view += 1;
    }

    // Ownership-transfer helper: consumes an owned tensor and moves its buffer
    fn into_rows(a: Tensor<i32>) -> Tensor<i32> {
        a.into_shape([2, 3])
    }

    let a = rt::arange(6.0).into_shape([2, 3]);
    let a_ptr = a.as_ptr();
    let view = a.view();
    assert_eq!(view.as_ptr(), a_ptr);

    // A consumed view can be rebuilt from the owner, or replaced by a reference
    let means = row_means(view);
    let means_rebuilt = row_means(a.view());
    let means_borrowed = row_means(&a);
    assert_eq!(means.to_vec(), vec![1.0, 4.0]);
    assert!(rt::allclose(&means, &means_rebuilt, None));
    assert!(rt::allclose(&means, &means_borrowed, None));
    assert_eq!(a.as_ptr(), a_ptr);

    let mut b = rt::arange(4);
    let b_ptr = b.as_ptr();
    bump_inplace(b.view_mut());
    assert_eq!(b.as_ptr(), b_ptr);
    assert_eq!(b.to_vec(), vec![1, 2, 3, 4]);

    let c = rt::arange(6);
    let c_ptr = c.as_ptr();
    let rows = into_rows(c);
    assert_eq!(rows.as_ptr(), c_ptr);
    assert_eq!(rows.shape(), &[2, 3]);
    assert_eq!(rows.i((1, 2)).to_scalar(), 5);

    println!("row means: {:?}", means.to_vec());
    // output: row means: [1.0, 4.0]
    println!("rebuilt/borrowed equal: {}", rt::allclose(&means, &means_rebuilt, None));
    // output: rebuilt/borrowed equal: true
    println!("in-place result: {:?}", b.to_vec());
    // output: in-place result: [1, 2, 3, 4]
    println!("owned rows shape {:?}, buffer reused: {}", rows.shape(), rows.as_ptr() == c_ptr);
    // output: owned rows shape [2, 3], buffer reused: true
    // ANCHOR_END: own_signature_01
}

#[test]
fn example_no_redundant_to_owned() {
    // ANCHOR: own_no_redundant_to_owned_01
    let a = rt::arange(12.0).into_shape([3, 4]);
    let b = rt::full(([3, 4], 10.0));

    // Good: consume the owned arithmetic result with into_shape; the buffer is reused
    let sum = &a + &b;
    let sum_ptr = sum.as_ptr();
    let good: Tensor<f64> = sum.into_shape([2, 6]);
    assert_eq!(good.as_ptr(), sum_ptr);
    assert_eq!(good.shape(), &[2, 6]);
    assert_eq!(good.stride(), &[6, 1]);

    // Wasteful: to_owned clones the owned sum, then into_owned clones the Cow view
    let sum2 = &a + &b;
    let sum2_ptr = sum2.as_ptr();
    let cloned = sum2.to_owned();
    assert_ne!(cloned.as_ptr(), sum2_ptr);
    let cloned_ptr = cloned.as_ptr();
    let wasteful: Tensor<f64> = cloned.reshape([2, 6]).into_owned();
    assert_ne!(wasteful.as_ptr(), cloned_ptr);
    assert!(rt::allclose(&good, &wasteful, None));

    // Required copy: `a` is only borrowed through a view and must stay alive
    let view = a.view();
    let view_ptr = view.as_ptr();
    let borrowed: Tensor<f64> = view.reshape([2, 6]).into_owned();
    assert_ne!(borrowed.as_ptr(), view_ptr);
    assert_eq!(a.as_ptr(), view_ptr);
    assert_eq!(a.shape(), &[3, 4]);
    assert_eq!(borrowed.shape(), &[2, 6]);
    assert_eq!(borrowed.i((1, 5)).to_scalar(), 11.0);

    // A reshape that must copy returns an owned Cow; into_owned moves it without another copy
    let transposed = rt::arange(6.0).into_shape([2, 3]).into_transpose([1, 0]);
    let cow: TensorCow<'_, f64> = transposed.reshape([2, 3]);
    assert!(cow.is_owned());
    let cow_ptr = cow.as_ptr();
    let moved: Tensor<f64> = cow.into_owned();
    assert_eq!(moved.as_ptr(), cow_ptr);
    assert_eq!(moved.i((0, 2)).to_scalar(), 1.0);

    // The same reshape returns another owned Cow; to_owned would copy that Cow again
    let cow2: TensorCow<'_, f64> = transposed.reshape([2, 3]);
    assert!(cow2.is_owned());
    let cow2_ptr = cow2.as_ptr();
    let wasted_cow: Tensor<f64> = cow2.to_owned();
    assert_ne!(wasted_cow.as_ptr(), cow2_ptr);
    assert!(rt::allclose(&moved, &wasted_cow, None));

    println!("good reuses sum buffer: {}", good.as_ptr() == sum_ptr);
    // output: good reuses sum buffer: true
    println!("wasteful allocates: {} {}", cloned.as_ptr() != sum2_ptr, wasteful.as_ptr() != cloned_ptr);
    // output: wasteful allocates: true true
    println!("good == wasteful: {}", rt::allclose(&good, &wasteful, None));
    // output: good == wasteful: true
    println!("required copy from borrowed view: {}", borrowed.as_ptr() != view_ptr);
    // output: required copy from borrowed view: true
    println!("owned cow moved without copy: {}", moved.as_ptr() == cow_ptr);
    // output: owned cow moved without copy: true
    println!("to_owned on owned cow copies: {}", wasted_cow.as_ptr() != cow2_ptr);
    // output: to_owned on owned cow copies: true
    // ANCHOR_END: own_no_redundant_to_owned_01
}

#[test]
fn example_call_forms() {
    // ANCHOR: own_call_forms_01
    // Borrowing both operands allocates a new tensor
    let a = rt::arange(4);
    let b = rt::full(([4], 10));
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let borrowed = &a + &b;
    assert_ne!(borrowed.as_ptr(), a_ptr);
    assert_ne!(borrowed.as_ptr(), b_ptr);
    assert_eq!(borrowed.to_vec(), vec![10, 11, 12, 13]);

    // Consuming an owned operand can reuse its buffer
    let reused = a + &b;
    assert_eq!(reused.as_ptr(), a_ptr);
    assert_eq!(reused.to_vec(), vec![10, 11, 12, 13]);

    // Associated method and rt:: call are the same operation
    let x = rt::arange(6.0).into_shape([2, 3]);
    let by_method: TensorCow<'_, f64> = x.reshape([3, 2]);
    let by_function: TensorCow<'_, f64> = rt::reshape(&x, [3, 2]);
    assert!(rt::allclose(&by_method, &by_function, None));

    // Multiple parameters of a creation call travel as one tuple
    let stepped: Tensor<i32> = rt::arange((0, 6, 2));
    assert_eq!(stepped.to_vec(), vec![0, 2, 4]);

    // None selects the default tolerances: rtol = 1e-5, atol = 1e-8 for f64
    let approx = x.mapv(|v| v + 1.0e-9);
    let close = rt::allclose(&x, &approx, None);
    assert!(close);

    println!("borrowed allocates: {}", borrowed.as_ptr() != a_ptr && borrowed.as_ptr() != b_ptr);
    // output: borrowed allocates: true
    println!("consumed reuses buffer: {}", reused.as_ptr() == a_ptr);
    // output: consumed reuses buffer: true
    println!("method == function: {}", rt::allclose(&by_method, &by_function, None));
    // output: method == function: true
    println!("arange tuple: {:?}", stepped.to_vec());
    // output: arange tuple: [0, 2, 4]
    println!("None tolerances close: {}", close);
    // output: None tolerances close: true
    // ANCHOR_END: own_call_forms_01
}

#[test]
fn example_wasteful() {
    // ANCHOR: own_wasteful_01
    let a = rt::arange(12.0).into_shape([3, 4]);
    let b = rt::full(([3, 4], 1.0));
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    // Good chain: borrow the inputs, compute once, move the result through into_shape
    let sum = &a + &b;
    let sum_ptr = sum.as_ptr();
    let good: Tensor<f64> = sum.into_shape([2, 6]);
    assert_ne!(good.as_ptr(), a_ptr);
    assert_ne!(good.as_ptr(), b_ptr);
    assert_eq!(good.as_ptr(), sum_ptr);
    assert_eq!(good.shape(), &[2, 6]);
    assert_eq!(good.stride(), &[6, 1]);

    // Wasteful chain: copy both inputs, copy the sum, then copy again after reshaping
    let a_copy = a.to_owned();
    let b_copy = b.to_owned();
    let a_copy_diff = a_copy.as_ptr() != a_ptr;
    let b_copy_diff = b_copy.as_ptr() != b_ptr;
    assert!(a_copy_diff);
    assert!(b_copy_diff);
    let sum_w = a_copy + b_copy;
    let sum_w_ptr = sum_w.as_ptr();
    assert_ne!(sum_w_ptr, a_ptr);
    assert_ne!(sum_w_ptr, b_ptr);
    let duplicate: Tensor<f64> = sum_w.to_owned();
    let duplicate_diff = duplicate.as_ptr() != sum_w_ptr;
    assert!(duplicate_diff);
    let duplicate_ptr = duplicate.as_ptr();
    let reshaped = duplicate.into_shape([2, 6]);
    let reshaped_ptr = reshaped.as_ptr();
    assert_eq!(reshaped_ptr, duplicate_ptr);
    let wasteful: Tensor<f64> = reshaped.to_owned();
    let wasteful_diff = wasteful.as_ptr() != reshaped_ptr;
    assert!(wasteful_diff);
    assert_eq!(wasteful.shape(), good.shape());
    assert_eq!(wasteful.stride(), good.stride());
    assert!(rt::allclose(&good, &wasteful, None));

    println!("good: shape {:?}, stride {:?}", good.shape(), good.stride());
    // output: good: shape [2, 6], stride [6, 1]
    println!("good reuses sum buffer: {}", good.as_ptr() == sum_ptr);
    // output: good reuses sum buffer: true
    println!("wasteful copies inputs: {} {}", a_copy_diff, b_copy_diff);
    // output: wasteful copies inputs: true true
    println!("wasteful copies sum and result: {} {}", duplicate_diff, wasteful_diff);
    // output: wasteful copies sum and result: true true
    println!("values match: {}", rt::allclose(&good, &wasteful, None));
    // output: values match: true
    // ANCHOR_END: own_wasteful_01
}
