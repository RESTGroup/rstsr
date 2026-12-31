//! Batch walk for stacked (n-dimensional) linalg entries on BLAS devices.
//!
//! A stacked tensor holds one matrix per batch element: the `inner_ndim`
//! per-matrix axes are the last ones under `RowMajor` and the first ones under
//! `ColMajor` (the device default order); every other axis is a batch axis.
//!
//! The walk is a split plus two indexed accessors rather than a `map` family:
//! [`StackLayout`] holds the batch/inner split, and [`stack_slice_at`] /
//! [`stack_slice_at_mut`] hand out the slice of batch element `i`. An entry
//! zips any arity of inputs and outputs with a plain `for i in 0..stack.len()`
//! loop, so no per-arity walker is needed.

use num::Num;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;

/// Split a stacked shape into its batch shape and the `inner_ndim` per-matrix
/// axes. The matrix axes are last under `RowMajor`, first under `ColMajor`.
pub fn stack_split_shape(shape: &[usize], inner_ndim: usize, order: FlagOrder) -> Result<(Vec<usize>, Vec<usize>)> {
    let ndim = shape.len();
    rstsr_assert!(ndim >= inner_ndim, InvalidLayout, "linalg: expected at least {inner_ndim} dimensions, got {ndim}")?;
    Ok(match order {
        RowMajor => (shape[..ndim - inner_ndim].to_vec(), shape[ndim - inner_ndim..].to_vec()),
        ColMajor => (shape[inner_ndim..].to_vec(), shape[..inner_ndim].to_vec()),
    })
}

/// Shape of a stacked result whose per-slice shape is `inner_shape`.
pub fn stack_shape(batch_shape: &[usize], inner_shape: &[usize], order: FlagOrder) -> Vec<usize> {
    match order {
        RowMajor => [batch_shape, inner_shape].concat(),
        ColMajor => [inner_shape, batch_shape].concat(),
    }
}

/// Split a stacked layout into (batch, inner) layouts, offset unchanged.
pub fn stack_split_layout(
    layout: &Layout<IxD>,
    inner_ndim: usize,
    order: FlagOrder,
) -> Result<(Layout<IxD>, Layout<IxD>)> {
    let ndim = layout.ndim();
    rstsr_assert!(ndim >= inner_ndim, InvalidLayout, "linalg: expected at least {inner_ndim} dimensions, got {ndim}")?;
    let axis = inner_ndim as isize;
    match order {
        // a stack with no inner axes is all batch; `-0` would split at the front
        RowMajor if inner_ndim == 0 => layout.dim_split_at(ndim as isize),
        RowMajor => layout.dim_split_at(-axis),
        ColMajor => {
            let (inner, batch) = layout.dim_split_at(axis)?;
            Ok((batch, inner))
        },
    }
}

/// A stacked layout split into its batch axes and per-matrix axes.
#[derive(Clone, Debug)]
pub struct StackLayout {
    batch: Layout<IxD>,
    inner: Layout<IxD>,
    n_batch: usize,
}

impl StackLayout {
    /// Split a stacked layout of `inner_ndim` per-matrix axes.
    pub fn new(layout: &Layout<IxD>, inner_ndim: usize, order: FlagOrder) -> Result<Self> {
        let (batch, inner) = stack_split_layout(layout, inner_ndim, order)?;
        let n_batch = batch.shape().iter().product();
        Ok(Self { batch, inner, n_batch })
    }

    /// The batch shape.
    pub fn batch_shape(&self) -> &[usize] {
        self.batch.shape().as_ref()
    }

    /// The per-matrix shape.
    pub fn inner_shape(&self) -> &[usize] {
        self.inner.shape().as_ref()
    }

    /// Number of batch elements (product of the batch axes).
    pub fn len(&self) -> usize {
        self.n_batch
    }

    /// Whether the stack is empty (a zero-size batch axis).
    pub fn is_empty(&self) -> bool {
        self.n_batch == 0
    }

    /// Layout of the matrix slice of batch element `i`, offset included.
    pub fn slice_layout(&self, i: usize) -> Result<Layout<IxD>> {
        rstsr_assert!(i < self.len(), ValueOutOfRange, "stack: batch index {i} out of range (len {})", self.len())?;
        let off = self.offsets()?.nth(i).unwrap_or(0);
        let mut inner = self.inner.clone();
        // SAFETY: the offset comes from iterating the batch part of the same
        // validated parent layout, so the inner block stays in-bounds.
        unsafe {
            inner.set_offset(off);
        }
        Ok(inner)
    }

    /// Offsets of the matrix slices, in batch order.
    pub fn offsets(&self) -> Result<impl Iterator<Item = usize> + '_> {
        IterLayout::new(&self.batch, TensorIterOrder::C)
    }
}

/// Reject a mutable batch layout with a zero-stride (broadcast) batch axis:
/// slices of such a view would alias one physical buffer in place.
pub fn check_mutable_batch_stack(stack: &StackLayout) -> Result<()> {
    if stack.is_empty() || stack.inner.shape().iter().product::<usize>() == 0 {
        return Ok(()); // empty batches and zero-size matrices hold no elements to alias
    }
    for (&d, &s) in stack.batch.shape().iter().zip(stack.batch.stride().iter()) {
        if d > 1 && s == 0 {
            return Err(rstsr_error!(
                InvalidLayout,
                "mutable stack input cannot have a zero-stride (broadcast) batch axis of extent {d}; pass a read-only view"
            ));
        }
    }
    Ok(())
}

/// Read-only view of the matrix slice of batch element `i` of `a`.
///
/// `stack` must be `StackLayout::new(a.layout(), ..)`. The slice's storage is
/// rebuilt from `a` (as `view()` builds it), so any view kind is walked
/// without copies; each yielded borrow ends with the enclosing statement.
pub fn stack_slice_at<'a, T, B>(
    a: TensorView<'a, T, B, IxD>,
    stack: &StackLayout,
    i: usize,
) -> Result<TensorView<'a, T, B, IxD>>
where
    B: DeviceAPI<T>,
{
    let layout = stack.slice_layout(i)?;
    let (storage, _) = a.into_raw_parts();
    // SAFETY: `slice_layout` only advances the offset within the parent buffer.
    Ok(unsafe { TensorView::new_unchecked(storage, layout) })
}

/// Mutable view of the matrix slice of batch element `i` of `a`.
///
/// Takes `a` by value (a view handle); the returned slice borrows the same
/// parent data, so the caller re-creates `a` for the next index.
pub fn stack_slice_at_mut<'a, T, B>(
    a: TensorMut<'a, T, B, IxD>,
    stack: &StackLayout,
    i: usize,
) -> Result<TensorMut<'a, T, B, IxD>>
where
    B: DeviceAPI<T>,
{
    let layout = stack.slice_layout(i)?;
    let (storage, _) = a.into_raw_parts();
    // SAFETY: `slice_layout` only advances the offset within the parent buffer.
    Ok(unsafe { TensorMut::new_unchecked(storage, layout) })
}

/// Call `f(i, slice)` on each matrix slice of `a` in order, preserving whether
/// `a` holds an immutable or mutable reference without materializing the stack.
pub fn stack_for_each_ref<T, B, F>(a: TensorReference<'_, T, B, IxD>, stack: &StackLayout, mut f: F) -> Result<()>
where
    B: DeviceAPI<T>,
    F: for<'r> FnMut(usize, TensorReference<'r, T, B, Ix2>) -> Result<()>,
{
    if a.is_ref() {
        for i in 0..stack.len() {
            let slice = stack_slice_at(a.view(), stack, i)?.into_dim::<Ix2>();
            f(i, slice.into())?;
        }
    } else {
        check_mutable_batch_stack(stack)?;
        let mut a_mut = TensorMut::from(a);
        for i in 0..stack.len() {
            let slice = stack_slice_at_mut(a_mut.view_mut(), stack, i)?.into_dim::<Ix2>();
            f(i, slice.into())?;
        }
    }
    Ok(())
}

/// Split the right-hand side of a batched solve: `b` is `(batch_b, M, K)` or
/// the vector form `(batch_b, M)`, relative to `a`'s rank. Returns the batch
/// shape, the number of right-hand sides (1 for the vector form) and whether
/// `b` is a vector.
fn split_rhs(b: &[usize], ndim_a: usize, m: usize, order: FlagOrder, op: &str) -> Result<(Vec<usize>, usize, bool)> {
    let ndim_b = b.len();
    rstsr_assert!(ndim_b >= 1, InvalidLayout, "{op}: b must have at least 1 dimension")?;
    // the vector form is relative to a: b has one fewer inner axis than a
    let inner_ndim_b = ndim_b.checked_add(2).and_then(|v| v.checked_sub(ndim_a));
    rstsr_assert!(
        matches!(inner_ndim_b, Some(1..=2)),
        InvalidLayout,
        "{op}: b must be (..., M, K) or (..., M) for a's rank, got b of rank {ndim_b} for a of rank {ndim_a}"
    )?;
    let is_vec = inner_ndim_b == Some(1);
    let (batch_b, inner_b) = stack_split_shape(b, 2 - is_vec as usize, order)?;
    rstsr_assert_eq!(inner_b[0], m, InvalidLayout, "{op}: b's row dimension must match a, got {} vs {m}", inner_b[0])?;
    let k = if is_vec { 1 } else { inner_b[1] };
    Ok((batch_b, k, is_vec))
}

/// Broadcast plan for a batched solve: `a` is `(batch_a, M, M)` and `b` is
/// `(batch_b, M, K)` or the vector form `(M,)`; the two batch shapes broadcast
/// to `batch_out`. Matrix axes follow `order` (last two under `RowMajor`,
/// first two under `ColMajor`).
#[derive(Clone, Debug)]
pub struct SolvePlan {
    /// Broadcast batch shape of the solve.
    pub batch_out: Vec<usize>,
    /// Size of the square matrix `a`.
    pub m: usize,
    /// Number of right-hand sides (`1` for the vector form).
    pub k: usize,
    /// Whether `b` is the vector form, with the right-hand-side axis squeezed.
    pub is_vec: bool,
}

impl SolvePlan {
    /// Shape of the broadcast solution: `batch_out ++ [M, K]`, or
    /// `batch_out ++ [M]` for the vector form, per `order`.
    pub fn out_shape(&self, order: FlagOrder) -> Vec<usize> {
        let inner = if self.is_vec { vec![self.m] } else { vec![self.m, self.k] };
        stack_shape(&self.batch_out, &inner, order)
    }

    /// Shape of the broadcast matrix stack: `batch_out ++ [M, M]`, per `order`.
    pub fn a_shape(&self, order: FlagOrder) -> Vec<usize> {
        stack_shape(&self.batch_out, &[self.m, self.m], order)
    }
}

/// Validate shapes of a batched solve and plan its broadcast.
pub fn solve_plan(a: &[usize], b: &[usize], order: FlagOrder, op: &str) -> Result<SolvePlan> {
    let ndim_a = a.len();
    rstsr_assert!(ndim_a >= 2, InvalidLayout, "{op}: a must be at least 2-D, got {ndim_a}")?;
    let (batch_a, inner_a) = stack_split_shape(a, 2, order)?;
    rstsr_assert_eq!(
        inner_a[0],
        inner_a[1],
        InvalidLayout,
        "{op}: a must be square, got {}x{}",
        inner_a[0],
        inner_a[1]
    )?;
    let m = inner_a[0];
    let (batch_b, k, is_vec) = split_rhs(b, ndim_a, m, order, op)?;
    let batch_out = broadcast_shapes_f(&[batch_a, batch_b], order)?;
    Ok(SolvePlan { batch_out, m, k, is_vec })
}

/// Broadcast plan for a batched least-squares solve: `a` is `(batch_a, M, N)`
/// and `b` is `(batch_b, M, K)` or the vector form `(batch_b, M)`; the two
/// batch shapes broadcast to `batch_out`. Matrix axes follow `order` (last two
/// under `RowMajor`, first two under `ColMajor`).
#[derive(Clone, Debug)]
pub struct LstsqPlan {
    /// Broadcast batch shape of the least-squares solve.
    pub batch_out: Vec<usize>,
    /// Row count `M` of the matrix `a`.
    pub m: usize,
    /// Column count `N` of the matrix `a`.
    pub n: usize,
    /// Number of right-hand sides (`1` for the vector form).
    pub k: usize,
    /// Whether `b` is the vector form, with the right-hand-side axis squeezed.
    pub is_vec: bool,
}

impl LstsqPlan {
    /// Shape of the broadcast solution: `batch_out ++ [N, K]`, or
    /// `batch_out ++ [N]` for the vector form, per `order`.
    pub fn x_shape(&self, order: FlagOrder) -> Vec<usize> {
        let inner = if self.is_vec { vec![self.n] } else { vec![self.n, self.k] };
        stack_shape(&self.batch_out, &inner, order)
    }

    /// Shape of the singular values: `batch_out ++ [min(M, N)]`, per `order`.
    pub fn s_shape(&self, order: FlagOrder) -> Vec<usize> {
        stack_shape(&self.batch_out, &[self.m.min(self.n)], order)
    }

    /// Shape of the per-slice numerical ranks: the batch shape.
    pub fn rank_shape(&self) -> Vec<usize> {
        self.batch_out.clone()
    }

    /// Shape of the residual sums: `batch_out ++ [K]` for a matrix `b`, the
    /// batch shape for a vector `b`, and empty when `M <= N`.
    pub fn residual_shape(&self, order: FlagOrder) -> Vec<usize> {
        if self.m <= self.n {
            stack_shape(&self.batch_out, &[0], order)
        } else if self.is_vec {
            self.batch_out.clone()
        } else {
            stack_shape(&self.batch_out, &[self.k], order)
        }
    }

    /// Shape of the broadcast matrix stack: `batch_out ++ [M, N]`, per `order`.
    pub fn a_shape(&self, order: FlagOrder) -> Vec<usize> {
        stack_shape(&self.batch_out, &[self.m, self.n], order)
    }

    /// Shape of the broadcast right-hand-side stack: `batch_out ++ [M, K]`, or
    /// `batch_out ++ [M]` for the vector form, per `order`.
    pub fn b_shape(&self, order: FlagOrder) -> Vec<usize> {
        let inner = if self.is_vec { vec![self.m] } else { vec![self.m, self.k] };
        stack_shape(&self.batch_out, &inner, order)
    }
}

/// Validate shapes of a batched least-squares solve and plan its broadcast.
pub fn lstsq_plan(a: &[usize], b: &[usize], order: FlagOrder, op: &str) -> Result<LstsqPlan> {
    let ndim_a = a.len();
    rstsr_assert!(ndim_a >= 2, InvalidLayout, "{op}: a must be at least 2-D, got {ndim_a}")?;
    let (batch_a, inner_a) = stack_split_shape(a, 2, order)?;
    let (m, n) = (inner_a[0], inner_a[1]);
    let (batch_b, k, is_vec) = split_rhs(b, ndim_a, m, order, op)?;
    let batch_out = broadcast_shapes_f(&[batch_a, batch_b], order)?;
    Ok(LstsqPlan { batch_out, m, n, k, is_vec })
}

/// Solve every system of the planned stack: run `kernel` on the matrix slice
/// of `a` (broadcast to the plan) and the matching solution buffer.
///
/// An immutable `b` gets a freshly allocated solution; a mutable `b` is solved
/// in place when its batch fits the broadcast batch (the in-place solve cannot
/// grow) and each matrix slice is `c_prefer` or `f_prefer` (`ld` gaps allowed),
/// with a per-slice work buffer written back only for slices matching neither
/// preference. A mutable `b` with a zero-stride (broadcast) batch axis is an
/// `InvalidLayout` error. The vector form `(M,)` is solved as one `(M, 1)`
/// column per slice.
pub fn solve_stack_f<'b, T, B, F>(
    a: TensorView<'_, T, B, IxD>,
    b: TensorReference<'b, T, B, IxD>,
    plan: &SolvePlan,
    order: FlagOrder,
    mut kernel: F,
) -> Result<TensorMutable<'b, T, B, IxD>>
where
    T: Num + Clone,
    B: DeviceAPI<T>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationNumAPI<T>
        + OpAssignArbitaryAPI<T, IxD, IxD>
        + OpAssignAPI<T, IxD>,
    F: FnMut(TensorView<'_, T, B, Ix2>, TensorMut<'_, T, B, Ix2>) -> Result<()>,
{
    solve_stack_enumerated_f(a, b, plan, order, |_, a_slice, b_slice| kernel(a_slice, b_slice))
}

/// [`solve_stack_f`] with the batch index of the slice handed to `kernel`,
/// for solves that read further per-slice operands (e.g. the factors of
/// `lu_solve`).
pub fn solve_stack_enumerated_f<'b, T, B, F>(
    a: TensorView<'_, T, B, IxD>,
    b: TensorReference<'b, T, B, IxD>,
    plan: &SolvePlan,
    order: FlagOrder,
    mut kernel: F,
) -> Result<TensorMutable<'b, T, B, IxD>>
where
    T: Num + Clone,
    B: DeviceAPI<T>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationNumAPI<T>
        + OpAssignArbitaryAPI<T, IxD, IxD>
        + OpAssignAPI<T, IxD>,
    F: FnMut(usize, TensorView<'_, T, B, Ix2>, TensorMut<'_, T, B, Ix2>) -> Result<()>,
{
    rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch, "solve: a and b are on different devices")?;

    let a_full = a.broadcast_to(plan.a_shape(order));
    let a_stack = StackLayout::new(a_full.layout(), 2, order)?;

    let b_is_ref = b.is_ref();
    if b_is_ref {
        // the solution cannot fit into an immutable input: allocate it and
        // materialize the (broadcast) right-hand side into the buffer — b is
        // both the solve's input and its output
        let mut out: Tensor<T, B, IxD> = zeros_f((plan.out_shape(order), a.device()))?;
        out.assign_f(b.broadcast_to(plan.out_shape(order)))?;
        let out_stack = StackLayout::new(out.layout(), if plan.is_vec { 1 } else { 2 }, order)?;
        for i in 0..a_stack.len() {
            let a_slice = stack_slice_at(a_full.view(), &a_stack, i)?.into_dim::<Ix2>();
            let mut b_slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?;
            if plan.is_vec {
                kernel(i, a_slice, b_slice.i_mut((.., None)).into_dim::<Ix2>())?;
            } else {
                kernel(i, a_slice, b_slice.into_dim::<Ix2>())?;
            }
        }
        Ok(TensorMutable::Owned(out))
    } else {
        // in place (or per-slice work buffer with write-back): b's batch must fit
        let b_inner = if plan.is_vec { 1 } else { 2 };
        let (batch_b, _) = stack_split_shape(b.shape(), b_inner, order)?;
        rstsr_assert_eq!(
            batch_b.as_slice(),
            plan.batch_out.as_slice(),
            InvalidLayout,
            "solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"
        )?;
        let b_stack = StackLayout::new(b.layout(), b_inner, order)?;
        check_mutable_batch_stack(&b_stack)?;
        let mut b_mut = TensorMut::from(b);
        for i in 0..a_stack.len() {
            let a_slice = stack_slice_at(a_full.view(), &a_stack, i)?.into_dim::<Ix2>();
            // Convert per slice in b's own preference: a c-/f-prefer slice stays in
            // place for a preference-aware kernel; only strided slices need scratch.
            let mut converted_b = overwritable_convert(stack_slice_at_mut(b_mut.view_mut(), &b_stack, i)?.into())?;
            if plan.is_vec {
                kernel(i, a_slice, converted_b.view_mut().i_mut((.., None)).into_dim::<Ix2>())?;
            } else {
                kernel(i, a_slice, converted_b.view_mut().into_dim::<Ix2>())?;
            }
            converted_b.clone_to_mut();
        }
        Ok(TensorMutable::Mut(b_mut))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstsr_core::prelude::*;

    fn device(order: FlagOrder) -> DeviceCpuSerial {
        let mut device = DeviceCpuSerial::default();
        device.set_default_order(order);
        device
    }

    // flat 0..24 in a (2, 3, 4) row-major stack: batch 1 starts at flat 12
    #[test]
    fn row_major_stack_offsets() {
        let device = device(RowMajor);
        let a: Tensor<f64, _, IxD> =
            rt::asarray(((0..24).map(|i| i as f64).collect::<Vec<_>>(), [2, 3, 4].c(), &device));
        let stack = StackLayout::new(a.layout(), 2, RowMajor).unwrap();
        assert_eq!(stack.batch_shape(), &[2]);
        assert_eq!(stack.inner_shape(), &[3, 4]);
        for i in 0..stack.len() {
            let s = stack_slice_at(a.view(), &stack, i).unwrap().into_dim::<Ix2>();
            assert_eq!(s[[0, 0]], 12.0 * i as f64);
            assert_eq!(s[[2, 3]], 12.0 * i as f64 + 11.0);
        }
    }

    // col-major (3, 4, 2): matrix axes first, batch axis last
    #[test]
    fn col_major_stack_offsets() {
        let device = device(ColMajor);
        let a: Tensor<f64, _, IxD> =
            rt::asarray(((0..24).map(|i| i as f64).collect::<Vec<_>>(), [3, 4, 2].f(), &device));
        assert_eq!(a.layout().stride().to_vec(), vec![1, 3, 12]);
        let stack = StackLayout::new(a.layout(), 2, ColMajor).unwrap();
        assert_eq!(stack.batch_shape(), &[2]);
        assert_eq!(stack.inner_shape(), &[3, 4]);
        for i in 0..stack.len() {
            let s = stack_slice_at(a.view(), &stack, i).unwrap().into_dim::<Ix2>();
            assert_eq!(s[[0, 0]], 12.0 * i as f64);
            assert_eq!(s[[2, 3]], 12.0 * i as f64 + 11.0);
        }
    }

    // a stack with no inner axes keeps every axis in the batch, in both orders
    #[test]
    fn no_inner_axes_is_all_batch() {
        for order in [RowMajor, ColMajor] {
            let device = device(order);
            let a: Tensor<f64, _, IxD> =
                rt::asarray(((0..24).map(|i| i as f64).collect::<Vec<_>>(), [2, 3, 4].c(), &device));
            let stack = StackLayout::new(a.layout(), 0, order).unwrap();
            assert_eq!(stack.batch_shape(), &[2, 3, 4], "{order:?}");
            assert_eq!(stack.inner_shape(), &[] as &[usize], "{order:?}");
            assert_eq!(stack.len(), 24, "{order:?}");
        }
    }

    // a column-strided parent is non-contiguous; offsets must still land right
    #[test]
    fn non_contiguous_parent() {
        let device = device(RowMajor);
        let a: Tensor<f64, _, IxD> =
            rt::asarray(((0..48).map(|i| i as f64).collect::<Vec<_>>(), [2, 3, 8].c(), &device));
        let a = a.i((.., .., SliceI::new(None, None, 2)));
        let stack = StackLayout::new(a.layout(), 2, RowMajor).unwrap();
        assert_eq!(stack.inner_shape(), &[3, 4]);
        let s = stack_slice_at(a.view(), &stack, 1).unwrap().into_dim::<Ix2>();
        // element (2, 3) of batch 1 is flat index 24 + 2 * 8 + 3 * 2 = 46
        assert_eq!(s[[2, 3]], 46.0);
    }

    #[test]
    fn mutable_slices_write_through() {
        let device = device(RowMajor);
        let mut a: Tensor<f64, _, IxD> =
            rt::asarray(((0..12).map(|i| i as f64).collect::<Vec<_>>(), [3, 2, 2].c(), &device));
        let stack = StackLayout::new(a.layout(), 2, RowMajor).unwrap();
        for i in 0..stack.len() {
            let mut s = stack_slice_at_mut(a.view_mut(), &stack, i).unwrap().into_dim::<Ix2>();
            s.assign_f(rt::full(([2, 2], i as f64, &device))).unwrap();
        }
        let want: Vec<f64> = (0..12).map(|i| (i / 4) as f64).collect();
        assert_eq!(a.raw().to_vec(), want);
    }

    // fill logical positions of a 2-D slice without touching padding or other views
    fn fill_slice_2d(b: &mut TensorMut<'_, f64, DeviceCpuSerial, Ix2>, value: f64) -> Result<()> {
        let offsets: Vec<usize> = IterLayout::new(b.layout(), TensorIterOrder::C)?.collect();
        for off in offsets {
            b.raw_mut()[off] = value;
        }
        Ok(())
    }

    #[test]
    fn solve_stack_mutable_b_keeps_own_preference_in_place() -> Result<()> {
        let device = device(ColMajor);
        // 2-D a [3, 3] and b [3, 4] stored row-major: c_prefer on a ColMajor-order walk
        let a: Tensor<f64, _, IxD> = rt::asarray(((0..9).map(|i| i as f64).collect::<Vec<_>>(), [3, 3].f(), &device));
        let mut b: Tensor<f64, _, IxD> =
            rt::asarray(((0..12).map(|i| i as f64).collect::<Vec<_>>(), [3, 4].c(), &device));
        let plan = solve_plan(a.shape(), b.shape(), ColMajor, "solve")?;
        let base_ptr = b.view().as_ptr() as usize;

        let mut seen = Vec::new();
        let out = solve_stack_enumerated_f(a.view(), b.view_mut().into(), &plan, ColMajor, |_, _, b_slice| {
            seen.push((b_slice.as_ptr() as usize, b_slice.c_prefer(), b_slice.f_prefer()));
            let mut b2 = b_slice.into_dim::<Ix2>();
            fill_slice_2d(&mut b2, 7.0)
        })?;
        assert!(matches!(out, TensorMutable::Mut(_)));
        drop(out);
        assert_eq!(seen, vec![(base_ptr, true, false)]);
        assert_eq!(b.raw().to_vec(), vec![7.0; 12]);
        Ok(())
    }

    #[test]
    fn solve_stack_strided_mutable_b_uses_slice_scratch_and_writes_back() -> Result<()> {
        let device = device(ColMajor);
        let a: Tensor<f64, _, IxD> = rt::asarray(((0..9).map(|i| i as f64).collect::<Vec<_>>(), [3, 3].f(), &device));
        // b is columns 0, 2, 4 of a [3, 6] row-major buffer: strides [6, 2], non-contiguous
        let mut big = rt::asarray(((0..18).map(|i| i as f64).collect::<Vec<_>>(), [3, 6].c(), &device));
        let plan = solve_plan(a.shape(), &[3, 3], ColMajor, "solve")?;

        let mut big_view = big.view_mut();
        let b_view = big_view.i_mut((.., SliceI::new(None, None, 2)));
        let out =
            solve_stack_enumerated_f(a.view(), TensorReference::from(b_view), &plan, ColMajor, |_, _, b_slice| {
                // scratch handed to the kernel is compact in b's chosen preference
                assert!(b_slice.c_prefer() || b_slice.f_prefer());
                let mut b2 = b_slice.into_dim::<Ix2>();
                fill_slice_2d(&mut b2, -1.0)
            })?;
        assert!(matches!(out, TensorMutable::Mut(_)));
        drop(out);

        let got = big.raw().to_vec();
        for i in 0..3 {
            for j in 0..6 {
                let want = if j % 2 == 0 { -1.0 } else { (i * 6 + j) as f64 };
                assert_eq!(got[i * 6 + j], want, "element ({i}, {j})");
            }
        }
        Ok(())
    }

    #[test]
    fn stack_for_each_ref_preserves_mutability_and_writes_through() {
        let dev = device(RowMajor);
        let a: Tensor<f64, _, IxD> =
            rt::asarray(((0..24).map(|i| i as f64).collect::<Vec<_>>(), [2, 3, 4].c(), &dev)).into_dim::<IxD>();
        let stack = StackLayout::new(a.layout(), 2, RowMajor).unwrap();

        // immutable source: slices are read-only references, values seen in order
        let mut seen = Vec::new();
        stack_for_each_ref(a.view().into(), &stack, |i, slice| {
            assert!(slice.is_ref());
            seen.push(slice.view()[[0, 0]]);
            assert_eq!(slice.shape(), &[3, 4]);
            assert_eq!(i, seen.len() - 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, vec![0.0, 12.0]);

        // mutable source: slices are mutable references and writes land in `a`
        let mut a_mut = a.clone().into_dim::<IxD>();
        let mut a_mut_ref = TensorMut::from(a_mut.view_mut());
        stack_for_each_ref(TensorReference::from(a_mut_ref.view_mut()), &stack, |i, slice| {
            assert!(!slice.is_ref());
            let mut conv = overwritable_convert_with_order(slice, RowMajor).unwrap();
            conv.view_mut().fill(100.0 + i as f64);
            Ok(())
        })
        .unwrap();
        drop(a_mut_ref);
        for i in 0..2 {
            for r in 0..3 {
                for c in 0..4 {
                    assert_eq!(a_mut[[i, r, c]], 100.0 + i as f64);
                }
            }
        }
    }

    #[test]
    fn mutable_stack_rejects_zero_stride_batch_axis() {
        let dev = device(RowMajor);
        let base: Tensor<f64, _, IxD> =
            rt::asarray(((0..12).map(|i| i as f64).collect::<Vec<_>>(), [1, 3, 4].c(), &dev)).into_dim::<IxD>();
        let mut b_bcast = base.clone().into_dim::<Ix3>().into_broadcast([2, 3, 4]).into_dim::<IxD>();
        let stack = StackLayout::new(b_bcast.view().layout(), 2, RowMajor).unwrap();
        // read-only slices of the same layout are allowed
        assert_eq!(stack_slice_at(b_bcast.view(), &stack, 1).unwrap()[[0, 0]], 0.0);

        let err = check_mutable_batch_stack(&stack).unwrap_err();
        assert!(format!("{err}").contains("zero-stride"), "unexpected error: {err}");

        // empty batch axis (extent 0) and zero-size inner matrices both hold 0 elements and pass
        let empty_batch: Tensor<f64, _, IxD> = rt::zeros(([2usize, 0, 3, 3], &dev));
        let est_b = StackLayout::new(empty_batch.view().layout(), 2, RowMajor).unwrap();
        assert_eq!(est_b.batch_shape(), &[2, 0]);
        assert_eq!(est_b.len(), 0);
        assert!(est_b.batch.stride().contains(&0));
        check_mutable_batch_stack(&est_b).unwrap();

        let zero_inner: Tensor<f64, _, IxD> = rt::zeros(([2usize, 0, 0], &dev));
        let est_z = StackLayout::new(zero_inner.view().layout(), 2, RowMajor).unwrap();
        assert_eq!(est_z.len(), 2);
        assert!(est_z.batch.stride().contains(&0));
        check_mutable_batch_stack(&est_z).unwrap();

        let a_sq: Tensor<f64, _, IxD> =
            rt::asarray(((0..18).map(|i| (i + 1) as f64).collect::<Vec<_>>(), [2, 3, 3].c(), &dev)).into_dim::<IxD>();
        let plan = solve_plan(a_sq.shape(), b_bcast.shape(), RowMajor, "solve").unwrap();
        let b_for_solve: TensorReference<'_, f64, DeviceCpuSerial, IxD> = TensorReference::from(b_bcast.view_mut());
        let res = solve_stack_enumerated_f(a_sq.view(), b_for_solve, &plan, RowMajor, |_i, _a, _b| Ok(()));
        assert!(res.is_err());

        let b_for_each: TensorReference<'_, f64, DeviceCpuSerial, IxD> = TensorReference::from(b_bcast.view_mut());
        let err2 = stack_for_each_ref(b_for_each, &stack, |_i, _s| Ok(()));
        assert!(err2.is_err());
    }
}
