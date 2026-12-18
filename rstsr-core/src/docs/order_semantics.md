# Device default orders: [`RowMajor`] and [`ColMajor`]

RSTSR stores a tensor's data in a linear buffer, and a [`Layout`] (shape,
stride, offset) interprets that buffer as an n-dimensional object. The same
buffer admits two families of interpretation:

- **Row-major** (C-like, NumPy-like): the *last* axis varies fastest in
  memory; a freshly created tensor is C-contiguous.
- **Column-major** (F-like, Fortran/Julia-like): the *first* axis varies
  fastest in memory; a freshly created tensor is F-contiguous.

Which family is used by default is a property of the **device**, called the
*device default order*:

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(ColMajor); // or RowMajor; RowMajor is the default
                                   // under this crate's default features
```

This page explains what the default order affects. Individual functions also
state their own order behavior in their docstrings.

Order-independent functions carry the one-line notice "This function behaves
identically under [`RowMajor`] and [`ColMajor`] device default orders".
Order-dependent functions carry the **Row/Column Major Notice** warning.
(Functions documented before this convention are being retrofitted.)

## What the default order controls

Shape-driven operations consult the device default order when the user does
not pin an order themselves:

| Situation | Row-major default | Column-major default |
|--|--|--|
| Creation with shape input ([`zeros`], [`ones`], [`empty`], [`full`], [`eye`], and [`asarray`] with shape) | C-contiguous result | F-contiguous result |
| [`reshape`] family, when a copy is required | copy into C-contiguous | copy into F-contiguous |
| Broadcasting (element-wise operators, [`assign`](crate::tensor::assignment::assign()), [`broadcast_to`], ...) | shapes align from the last axis (NumPy rule) | shapes align from the first axis (Fortran/Julia rule) |
| [`to_contig`] / [`to_prefer`] with the device default order passed as `order` | C-contiguous result | F-contiguous result |
| Axis iteration with axis positions (`indexed_axes_iter`) | C traversal | F traversal |
| Axis iteration without positions (`axes_iter`) | process-wide [`TensorIterOrder`] default (initially `K`), not the device order | process-wide [`TensorIterOrder`] default (initially `K`), not the device order |
| Flattened visit order (the `reshape(-1)` sequence: [`repeat`] / [`roll`] with `axis = None`, [`nonzero`], the `unique_*` first-occurrence sequence) | row-major sequence | column-major sequence |

For `unique_*`, the finite orderable ascending values are value-defined and
order-independent; the kept ±0 encoding, NaN tail/payload order, `indices`,
NaN/complex `inverse` slots, and complex first-occurrence output follow the
default-order visit sequence.

[`assign`](crate::tensor::assignment::assign()) and slice assignment are
destination-bound: the destination shape is fixed. Before broadcasting,
rank-adding extent-1 source axes at the alignment frontier are ignored —
leading axes under [`RowMajor`] (NumPy's legacy leading-unit rule) and trailing
axes under [`ColMajor`] — and the broadcast must then yield exactly the
destination shape. The equality requirement is order-independent, while which
rank-adding sources are accepted is order-specific.

Layout-only manipulations ([`transpose`], slicing, [`flip`], ...) are not
affected at all. Element-wise computations are unaffected in their results.
Only the memory arrangement of newly allocated results follows the default
order.

The same holds for gathering operations whose selection is described by
coordinates rather than by a visit sequence: [`index_select`],
[`take_along_axis`], and [`array_index`] when its integer index arrays stay
together. Their shape and values are order-independent. Only the arrangement of
a newly allocated result, and anything that flattens it (`to_vec()`, `iter()`),
follows the device default order.

[`put_along_axis`] is a scatter rather than a gather, and its order dependence is
in the *values* broadcast, not in the destination: a lower-rank `values` tensor
aligns from the trailing axes under [`RowMajor`] and from the leading axes under
[`ColMajor`] before it is broadcast to the indices' shape. Equal-rank values (or
values already equal to the indices' shape) write the same logical positions in
both orders. When a rest slice repeats an index, the visit order along the
indexed axis is ascending in either device order, so the last occurrence along
that axis wins; the write itself does not follow the device traversal order.

[`array_index`] becomes *placement*-dependent on the order when its advanced
indexers are apart. Its placement rule is measured in the device's access order,
so a displaced run of index arrays goes to the front under [`RowMajor`] and to
the **back** under [`ColMajor`] (see its Row/Column Major Notice). The shape
vector can still coincide when the moved block and the axes it moves past have
equal extents; the logical positions of the values differ in either case.

Either way it reads its index arrays, and visits the broadcast dimensions they
describe, in the device order. That traversal is not observable in the result.

A boolean mask in [`array_index`] takes the same placement rule, but its count
dimension *is* the [`nonzero`] visit sequence. A mask of rank two or more
therefore gathers the same positions in a different order under [`ColMajor`].
The difference is in the values, not only in the arrangement, and belongs to the
same class as [`mask_select`]'s sequence below.

[`mask_select`] is the exception among the gathers. Its selection *sequence* is
the mask visit order, which follows the device default order by design. It does
not follow the row-major rule the Python Array API prescribes for boolean index
arrays, so on a column-major device even a 1-D result carries the column-major
sequence. Its result is allocated contiguously in the device default order, and
the block selected by the `j`-th true mask entry is the logical slice
`out[j, ...]`: under [`ColMajor`] the count axis is the fastest, so the selected
trailing blocks are interleaved in memory (memory offset `j + count * t`, with
`t` the trailing-block offset in device order) rather than adjacent.

For every other function, consult its own docstring notice rather than
assuming.

The rest of this page demonstrates the cases worth understanding in depth:
creation, iteration, broadcasting, and reshape.

## Row/column-major is not the same as c/f-contiguity

Row/column-major describes the *iteration* order, while c/f-contiguity describes
the *storage* order, and the two can disagree. A C-contiguous tensor on a
row-major device already stores its elements in iteration order, so flattening
it needs no copy. An F-contiguous tensor on the same device holds the same
logical values in a different memory sequence, so flattening it requires a copy.
The reshape section below works through this case.

## Iteration

Element iteration (`iter()`, and the mutable `iter_mut()`) walks the tensor in
the device default order, not in storage order. The same tensor therefore yields
the same values in a different sequence on the two devices:

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(RowMajor);
let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
let v: Vec<i32> = a.view().iter().copied().collect();
println!("{v:?}");
// [0, 1, 2, 3, 4, 5]
# assert_eq!(v, vec![0, 1, 2, 3, 4, 5]);
```

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(ColMajor);
let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
let v: Vec<i32> = a.view().iter().copied().collect();
println!("{v:?}");
// [0, 3, 1, 4, 2, 5]
# assert_eq!(v, vec![0, 3, 1, 4, 2, 5]);
```

The [`tensor_from_nested!`] macro always builds a row-major (C-contiguous)
layout, so both snippets hold the *same* buffer. Only the traversal order
differs.

## Creation: same shape, different memory arrangement

Creating by shape under the two orders produces tensors with identical logical
shapes but different strides. The same linear sequence fills the tensor; only
the mapping between logical indices and memory positions differs:

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(RowMajor);
let a = rt::arange((6, &device)).into_shape([2, 3]);
println!("{a}");
// [[ 0 1 2]
//  [ 3 4 5]]
println!("{:?}", a.layout());
// 2-Dim (dyn), contiguous: Cc
// shape: [2, 3], stride: [3, 1], offset: 0
```

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(ColMajor);
let a = rt::arange((6, &device)).into_shape([2, 3]);
println!("{a}");
// [[ 0 2 4]
//  [ 1 3 5]]
println!("{:?}", a.layout());
// 2-Dim (dyn), contiguous: Ff
// shape: [2, 3], stride: [1, 2], offset: 0
```

One exception to keep in mind: the [`tensor_from_nested!`] macro always
produces a row-major (C-contiguous) layout, regardless of the device default
order.

## Broadcasting: alignment from the last or the first axis

Under [`RowMajor`], shapes align from the **last** axis, the NumPy rule. Under
[`ColMajor`], shapes align from the **first** axis, the Fortran/Julia rule:

```rust
# use rstsr::prelude::*;
// A      (4d array):  8 x 1 x 6 x 1
// B      (3d array):      7 x 1 x 5
// row-major: aligned from the last axis
// ---------------------------------
// Result (4d array):  8 x 7 x 6 x 5
let shape1 = vec![8, 1, 6, 1];
let shape2 = vec![7, 1, 5];
let result = rt::broadcast_shapes(&[shape1, shape2], RowMajor);
println!("{result:?}");
// [8, 7, 6, 5]
# assert_eq!(result, vec![8, 7, 6, 5]);
```

```rust
# use rstsr::prelude::*;
// A      (4d array):  1 x 6 x 1 x 8
// B      (3d array):  5 x 1 x 7
// column-major: aligned from the first axis
// ---------------------------------
// Result (4d array):  5 x 6 x 7 x 8
let shape1 = vec![1, 6, 1, 8];
let shape2 = vec![5, 1, 7];
let result = rt::broadcast_shapes(&[shape1, shape2], ColMajor);
println!("{result:?}");
// [5, 6, 7, 8]
# assert_eq!(result, vec![5, 6, 7, 8]);
```

Code written NumPy-style usually keeps working under [`ColMajor`] only when
shapes are written Fortran-style, with dimensions pre-padded on the other side.

## Reshape: iteration invariance

[`reshape`] reads the input in the logical order given by its order (the device
default order, unless specified) and writes the values into the output in that
same order.

The i-th element in reading order of the input becomes the i-th element in
reading order of the output. Reshaping never changes the values, nor their order
in the reading sequence. It changes only the shape and, when layouts are
incompatible, the memory arrangement:

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(RowMajor);
let a = rt::arange((6, &device)).into_shape([2, 3]);
let b = a.reshape([3, 2]);
println!("{}", a.reshape([6]));
// [ 0 1 2 3 4 5]
println!("{}", b.reshape([6]));
// [ 0 1 2 3 4 5]
# assert_eq!(format!("{}", a.reshape([6])), "[ 0 1 2 3 4 5]");
# assert_eq!(format!("{}", b.reshape([6])), "[ 0 1 2 3 4 5]");
```

Which reshapes avoid a copy depends on the order. For a tensor that is
C-contiguous under [`RowMajor`] (or F-contiguous under [`ColMajor`]), the
contiguous run of axes is the *trailing* axes in the row-major case and the
*leading* axes in the column-major case. In the notation `(4, [6, 9])` used by
[`reshape`], the bracketed axes form one contiguous run.

Under [`ColMajor`], the same slice that was `(4, [6, 9])`-contiguous in the
row-major discussion of [`reshape`] merges its leading dimensions for free,
while merging across the boundary requires a copy:

```rust
# use rstsr::prelude::*;
let mut device = DeviceCpu::default();
device.set_default_order(ColMajor);
// contiguous situation: ([4, 6], 9); the first two dimensions are contiguous
let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
println!("{:?}", a.layout());
// 3-Dim (dyn), contiguous: f
// shape: [4, 6, 9], stride: [1, 4, 32], offset: 0

// merging the leading (contiguous) dimensions needs no copy
assert!(!a.reshape([24, 9]).is_owned());
// merging across the contiguity boundary requires a copy
assert!(a.reshape([4, 54]).is_owned());
```

See [`reshape`] for the full discussion of when data cloning happens.
