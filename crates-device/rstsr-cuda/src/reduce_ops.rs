//! Unary reductions on the CUDA backend: eleven rows, of which nine fit a **single-accumulator**
//! fold (kernel in `kernels::reduce_unary`) and two need a **pair** (`kernels::reduce_pair`).
//!
//! | trait | op | acc | identity | note |
//! |---|---|---|---|---|
//! | `OpSumAPI` | `Sum` | `T` | `0` | integers wrap; complex accumulator for a complex `T` |
//! | `OpProdAPI` | `Prod` | `T` | `1` | integers wrap; complex accumulator for a complex `T` |
//! | `OpMeanAPI` | `Mean` | `T` | NaN | empty input divides 0/0, like the CPU |
//! | `OpL2NormAPI` | `L2Norm` | `T::Real` | `0` | the squared magnitude lands in the real part |
//! | `OpMinAPI` | `Min` | `T` | float `+inf`, integer MAX | NaN-propagating floats; empty reduced axes raise |
//! | `OpMaxAPI` | `Max` | `T` | float `-inf`, integer MIN | NaN-propagating floats; empty reduced axes raise |
//! | `OpSumDtypeAPI` | `Sum` | `TOut` | `0` | CPU-compatible cast pairs; integers wrap |
//! | `OpProdDtypeAPI` | `Prod` | `TOut` | `1` | |
//! | `OpMeanDtypeAPI` | `Mean` | `TOut` | NaN | real-float output only |
//! | `OpAllAPI` | `All` | `int` | `1` | `bool` in, `bool` out |
//! | `OpAnyAPI` | `Any` | `int` | `0` | `bool` in, `bool` out |
//! | `OpCountNonZeroAPI` | `CountNonZero` | `u64` | `0` | `usize` out; real, integer, half and complex dtypes |
//! | `OpSumBoolAPI` | `CountNonZero` | `u64` | `0` | `bool` in, `usize` out |
//!
//! and the pair rows:
//!
//! | trait | op | acc | identity | note |
//! |---|---|---|---|---|
//! | `OpVarAPI` | `Var` | `(Σx, Σx²)` in `T` | `(0, 0)` | one-pass `Σx²/n − \|Σx/n\|²`, output `T::Real` |
//! | `OpStdAPI` | `Std` | `(Σx, Σx²)` in `T` | `(0, 0)` | `sqrt` of the same expression |
//!
//! `min`/`max` are the only rows that reject an empty contraction: the whole-array forms raise
//! when the tensor is empty, and the axes forms raise iff the **reduced** axes are empty. An axes
//! form over an empty output with nonempty reduced axes (shape `[2, 0]` reduced over axis 0)
//! returns an empty tensor, like the CPU devices.
//!
//! This is a sibling module to `operators.rs` rather than a block inside it: the nine impls, their
//! two helpers and their generic bounds are ~350 lines of one subject, and they are the only thing
//! in the crate with an accumulator type distinct from the operand type.
//!
//! # The rest of the family, and where it lives
//!
//! This module is only the *fold-shaped* rows. The others are implemented, but in modules of their
//! own, because each needs something this one does not have:
//!
//! - **`OpArgMinAPI`, `OpArgMaxAPI`, `OpNanArgMinAPI`, `OpNanArgMaxAPI`**, and the unraveled
//!   **`OpUnraveledArgMinAPI`, `OpUnraveledArgMaxAPI`** rows — [`crate::arg_ops`] on top of
//!   `kernels::reduce_arg`. The accumulator is a `(value, index)` pair that must move together, the
//!   empty state is not an identity value, and the index has to be raveled in the *logical* order,
//!   which is a precondition this module never has to state. The unraveled rows share that raveled
//!   pass and split/decompose coordinates in caller order.
//! - **`OpCumSumAPI`, `OpCumProdAPI`, `OpCumSumDtypeAPI`, `OpCumProdDtypeAPI`** —
//!   [`crate::scan_ops`] on top of `kernels::scan`. A scan is not a reduction: every prefix is an
//!   output, so there is no reduction plan; the grouped Hillis–Steele/warp/chunk arithmetic remains
//!   tolerance-based for floating outputs.
//! - **`OpVarDtypeAPI`, `OpStdDtypeAPI`** — the two rows at the end of this file. They are the same
//!   pair fold with `T` and `TOut` bound separately, which the kernel already supported.
//!
//! Integer `sum`/`prod` always wrap modulo their width. Explicit-output `sum`/`prod` (including
//! `trace_with_dtype`) accept every CPU-compatible `DTypeCastAPI` pair whose output supports
//! reduction arithmetic:
//!
//! ```no_run
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![1i32, 2], &device));
//! let sums = rt::sum_with_dtype::<i32, i64, _, _>(&a, ());
//! # assert_eq!(sums.to_scalar(), 3i64);
//! ```
//!
//! ```no_run
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![1i32, 2], &device));
//! let products = rt::prod_with_dtype::<i32, i64, _, _>(&a, ());
//! # assert_eq!(products.to_scalar(), 2i64);
//! ```
//!
//! ```no_run
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![1i32, 2, 3, 4], [2, 2].c(), &device));
//! let diagonal = rt::trace_with_dtype::<i32, i64, _, _>(&a, ());
//! # assert_eq!(diagonal.to_scalar(), 5i64);
//! ```
//!
//! Complex-to-real accumulation is refused at compile time by `DTypeCastAPI`, as on CPU:
//!
//! ```compile_fail,E0277
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![num::Complex::new(1.0, 2.0)], &device));
//! rt::sum_with_dtype::<num::Complex<f64>, f64, _, _>(&a, ());
//! ```
//!
//! `mean`/`var`/`std` retain real-float output bounds:
//!
//! ```compile_fail,E0277
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![1i32, 2], &device));
//! rt::mean_with_dtype::<i32, i64, _, _>(&a, ());
//! ```
//!
//! ```compile_fail,E0277
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![1.0f64, 2.0], &device));
//! rt::var_with_dtype::<f64, num::Complex<f64>, _, _>(&a, ());
//! ```
//!
//! ```compile_fail,E0277
//! use rstsr::prelude::*;
//! # #[cfg(rstsr_hip)]
//! # use rstsr_hip::prelude_dev::*;
//! # #[cfg(not(rstsr_hip))]
//! # use rstsr_cuda::prelude_dev::*;
//! let device = DeviceCuda::new(0);
//! let a = rt::asarray((vec![1.0f64, 2.0], &device));
//! rt::std_with_dtype::<f64, num::Complex<f64>, _, _>(&a, ());
//! ```
//!
//! What is still absent, and why:
//!
//! - **`OpAllCloseAPI::allclose_axes`**: `unimplemented!()` on the CPU too, so the CUDA impl
//!   mirrors that and only provides `allclose_all`. The all-element form is the fused isclose
//!   kernel (kernels/isclose.rs): the promoted `isclose` predicate is evaluated elementwise over
//!   the broadcast layouts, so broadcast/strided operands are planned, not compacted first.
#![allow(clippy::type_complexity)]
use crate::backend::BACKEND_LOWER as backend;

use core::mem::MaybeUninit;

use num::{complex::ComplexFloat, Float, Zero};

use crate::dtype::{CudaArith, CudaEqCmp, CudaReal};
use crate::kernels::reduce_pair::{reduce_pair_launch, PairOp};
use crate::kernels::reduce_plan::{classify_reduce_k, ReducePlanK};
use crate::kernels::reduce_unary::{reduce_unary_launch, AccSpec, ReduceAcc, UnaryOp};
use crate::prelude_dev::*;

/// The four things every one of these methods does, in one place.
///
/// The output layout is the only part that mirrors the CPU (`layout_for_array_copy(&lm, K)`); it is
/// part of the observable contract, because a different axis order would give the same numbers with
/// different strides depending on which device ran the op.
///
/// The `DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>` bound is not redundant with
/// `DeviceRawAPI<MaybeUninit<TOut>, …>`: `full_impl`/`empty_impl`/`to_cpu_vec` all name the *plain*
/// projection, and a projection on a generic parameter has to be pinned explicitly or it stays
/// opaque. For the six same-type impls the compiler gets it from `DeviceRawAPI<T, Raw =
/// CudaBuffer<T>>` for free, which is why only the generic-`TOut` cases need it spelled out.
use crate::dtype::CudaDType;
fn reduce_axes_impl<TIn, TOut>(
    device: &DeviceCuda,
    op: UnaryOp,
    acc: AccSpec,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axes: &[isize],
    empty_fill: TOut,
) -> Result<(Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda>, Layout<IxD>)>
where
    TIn: CudaDType,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
{
    reduce_axes_setup_k(device, a, la, axes, empty_fill, |c, lc, a, las, plan| {
        reduce_unary_launch(device, op, acc, c, lc, a, las, plan)
    })
}

/// Split, output layout, plan, and the empty-input fill-versus-allocate decision.
fn reduce_axes_setup_k<TIn, TOut, F>(
    device: &DeviceCuda,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axes: &[isize],
    empty_fill: TOut,
    launch: F,
) -> Result<(Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda>, Layout<IxD>)>
where
    TIn: CudaDType,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
    F: FnOnce(
        &mut CudaBuffer<MaybeUninit<TOut>>,
        &Layout<IxD>,
        &CudaBuffer<TIn>,
        &Layout<IxD>,
        &ReducePlanK,
    ) -> Result<()>,
{
    let (las, lm) = la.dim_split_axes(axes)?;
    let lo = layout_for_array_copy(&lm, TensorIterOrder::K)?;
    let n_out = lo.size();

    let plan = classify_reduce_k(la, &lo, axes, core::mem::size_of::<TIn>(), device.ordinal_obj().device_tuning())?;

    let mut st: Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda> = if plan.n_contract == 0 || n_out == 0 {
        device.full_impl(n_out, empty_fill)?
    } else {
        // SAFETY: the kernel writes all `n_out` elements before the buffer is read, which is the
        // contract `empty_impl` asks the caller to uphold.
        unsafe { device.empty_impl(n_out)? }
    };

    if plan.n_contract > 0 && n_out > 0 {
        let buf: &mut CudaBuffer<TOut> = st.raw_mut();
        let buf_uninit: &mut CudaBuffer<MaybeUninit<TOut>> =
            unsafe { &mut *(buf as *mut CudaBuffer<TOut> as *mut CudaBuffer<MaybeUninit<TOut>>) };

        launch(buf_uninit, &lo, a, &las, &plan)?;
    }

    Ok((st, lo))
}

/// `*_all`: reduce every axis and take the single element back.
fn reduce_all_impl<TIn, TOut>(
    device: &DeviceCuda,
    op: UnaryOp,
    acc: AccSpec,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    empty_fill: TOut,
) -> Result<TOut>
where
    TIn: CudaDType,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>
        + DeviceToCpuAPI<TOut>,
{
    // Every axis, which the classifier turns into a rank-0 output of one element.
    let axes: Vec<isize> = (0..la.ndim() as isize).collect();
    let (st, _lo) = reduce_axes_impl(device, op, acc, a, la, &axes, empty_fill)?;

    let host: Vec<TOut> = DeviceToCpuAPI::<TOut>::to_cpu_vec::<DataOwned<CudaBuffer<TOut>>>(&st)?;
    match host.into_iter().next() {
        Some(v) => Ok(v),
        None => rstsr_raise!(InvalidValue, "{backend} reduce: full reduction produced no element"),
    }
}

impl<T, D> OpSumAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceToCpuAPI<T>,
    // Only `Zero` is needed, and only for the empty-input fill: the addition happens in the kernel.
    T: CudaDType + ReduceAcc + num::Zero,
    D: DimAPI,
{
    type TOut = T;

    fn sum_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<T> {
        reduce_all_impl(self, UnaryOp::Sum, T::SPEC, a, &la.to_dim::<IxD>()?, T::zero())
    }

    fn sum_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Sum, T::SPEC, a, &la.to_dim::<IxD>()?, axes, T::zero())
    }
}

impl<T, D> OpProdAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceToCpuAPI<T>,
    T: CudaDType + ReduceAcc + num::One,
    D: DimAPI,
{
    type TOut = T;

    fn prod_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<T> {
        reduce_all_impl(self, UnaryOp::Prod, T::SPEC, a, &la.to_dim::<IxD>()?, T::one())
    }

    fn prod_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Prod, T::SPEC, a, &la.to_dim::<IxD>()?, axes, T::one())
    }
}

/// Empty-input fill of `mean`, which is `0/0` — NaN for a real and a complex accumulator alike,
/// and the same expression the CPU's `f_out` evaluates on an empty input.
fn mean_nan<T: Zero + core::ops::Div<Output = T>>() -> T {
    T::zero() / T::zero()
}

impl<T, D> OpMeanAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceToCpuAPI<T>,
    // `ComplexFloat` covers the empty-input fill: an empty mean is `0/0`, and the CPU returns NaN
    // too. It is the wider bound: a real `T` is a `ComplexFloat` of its own.
    T: CudaDType + ReduceAcc + ComplexFloat,
    D: DimAPI,
{
    type TOut = T;

    fn mean_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<T> {
        reduce_all_impl(self, UnaryOp::Mean, T::SPEC, a, &la.to_dim::<IxD>()?, mean_nan::<T>())
    }

    fn mean_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Mean, T::SPEC, a, &la.to_dim::<IxD>()?, axes, mean_nan::<T>())
    }
}

impl<T, D> OpL2NormAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<T::Real, Raw = CudaBuffer<T::Real>>
        + DeviceRawAPI<MaybeUninit<T::Real>, Raw = CudaBuffer<MaybeUninit<T::Real>>>
        + DeviceCreationAnyAPI<T::Real>
        + DeviceToCpuAPI<T::Real>,
    // The fold squares the magnitude element by element, so a complex operand accumulates in its
    // real part and a real one in itself; `T::Real` is the output type either way. One impl over
    // both kinds: `ComplexFloat` is the bound that covers both, and two impls keyed on
    // `Float`/`ComplexFloat` would overlap because the compiler cannot rule out a type
    // implementing both.
    T: CudaDType + ComplexFloat,
    T::Real: CudaDType + ReduceAcc + num::Zero,
    D: DimAPI,
{
    type TOut = T::Real;

    fn l2_norm_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<T::Real> {
        reduce_all_impl(self, UnaryOp::L2Norm, T::Real::SPEC, a, &la.to_dim::<IxD>()?, T::Real::zero())
    }

    fn l2_norm_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::L2Norm, T::Real::SPEC, a, &la.to_dim::<IxD>()?, axes, T::Real::zero())
    }
}

impl<T, D> OpMinAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceToCpuAPI<T>,
    T: CudaDType + CudaReal + ReduceAcc + num::Zero,
    D: DimAPI,
{
    type TOut = T;

    fn min_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<T> {
        if la.size() == 0 {
            rstsr_raise!(InvalidValue, "zero-size array is not supported for min")?;
        }
        // The fill is unreachable: a zero-size input raises above, so `n_contract` is never 0 here.
        reduce_all_impl(self, UnaryOp::Min, T::SPEC, a, &la.to_dim::<IxD>()?, T::zero())
    }

    fn min_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        let la = la.to_dim::<IxD>()?;
        let (layout_axes, _) = la.dim_split_axes(axes)?;
        if layout_axes.size() == 0 {
            rstsr_raise!(InvalidValue, "zero-size array is not supported for min")?;
        }
        reduce_axes_impl(self, UnaryOp::Min, T::SPEC, a, &la, axes, T::zero())
    }
}

impl<T, D> OpMaxAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + DeviceToCpuAPI<T>,
    T: CudaDType + CudaReal + ReduceAcc + num::Zero,
    D: DimAPI,
{
    type TOut = T;

    fn max_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<T> {
        if la.size() == 0 {
            rstsr_raise!(InvalidValue, "zero-size array is not supported for max")?;
        }
        reduce_all_impl(self, UnaryOp::Max, T::SPEC, a, &la.to_dim::<IxD>()?, T::zero())
    }

    fn max_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        let la = la.to_dim::<IxD>()?;
        let (layout_axes, _) = la.dim_split_axes(axes)?;
        if layout_axes.size() == 0 {
            rstsr_raise!(InvalidValue, "zero-size array is not supported for max")?;
        }
        reduce_axes_impl(self, UnaryOp::Max, T::SPEC, a, &la, axes, T::zero())
    }
}

// --- explicit-output-dtype variants -------------------------------------------------------------
//
// The same kernel with `@TACC@ = TOut`: each element is cast before arithmetic, as `into_cast`
// does on CPU. `DTypeCastAPI` excludes complex-to-real pairs at compile time; real, bool, integer
// and complex-to-complex pairs use the shared cast-expression helper without a host cast copy.

impl<T, TOut, D> OpSumDtypeAPI<T, TOut, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
    T: CudaDType + DTypeCastAPI<TOut>,
    TOut: CudaDType + CudaArith + ReduceAcc + num::Zero,
    D: DimAPI,
{
    fn sum_axes_dtype(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<TOut>>::Raw>, TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Sum, TOut::SPEC, a, &la.to_dim::<IxD>()?, axes, TOut::zero())
    }
}

impl<T, TOut, D> OpProdDtypeAPI<T, TOut, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
    T: CudaDType + DTypeCastAPI<TOut>,
    TOut: CudaDType + CudaArith + ReduceAcc + num::One,
    D: DimAPI,
{
    fn prod_axes_dtype(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<TOut>>::Raw>, TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Prod, TOut::SPEC, a, &la.to_dim::<IxD>()?, axes, TOut::one())
    }
}

impl<T, TOut, D> OpMeanDtypeAPI<T, TOut, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
    T: CudaDType + DTypeCastAPI<TOut>,
    TOut: CudaDType + CudaReal + ReduceAcc + num::Float,
    D: DimAPI,
{
    fn mean_axes_dtype(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<TOut>>::Raw>, TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Mean, TOut::SPEC, a, &la.to_dim::<IxD>()?, axes, TOut::nan())
    }
}

// --- predicates and counts ----------------------------------------------------------------------
//
// `all`/`any` accumulate in `int` and `count_nonzero` in `unsigned long long`, so these are the
// rows whose `AccSpec` is a constant rather than the operand's own type. The tree code is
// unchanged: only the fold differs, using the element's dtype to build the predicate.

impl<D> OpAllAPI<bool, D> for DeviceCuda
where
    Self: DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>
        + DeviceCreationAnyAPI<bool>
        + DeviceToCpuAPI<bool>,
    D: DimAPI,
{
    type TOut = bool;

    fn all_all(&self, a: &CudaBuffer<bool>, la: &Layout<D>) -> Result<bool> {
        // `all([]) == true`: the identity doubles as the empty-input fill, exactly as on the CPU.
        reduce_all_impl(self, UnaryOp::All, AccSpec::INT, a, &la.to_dim::<IxD>()?, true)
    }

    fn all_axes(
        &self,
        a: &CudaBuffer<bool>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::All, AccSpec::INT, a, &la.to_dim::<IxD>()?, axes, true)
    }
}

impl<D> OpAnyAPI<bool, D> for DeviceCuda
where
    Self: DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<MaybeUninit<bool>, Raw = CudaBuffer<MaybeUninit<bool>>>
        + DeviceCreationAnyAPI<bool>
        + DeviceToCpuAPI<bool>,
    D: DimAPI,
{
    type TOut = bool;

    fn any_all(&self, a: &CudaBuffer<bool>, la: &Layout<D>) -> Result<bool> {
        reduce_all_impl(self, UnaryOp::Any, AccSpec::INT, a, &la.to_dim::<IxD>()?, false)
    }

    fn any_axes(
        &self,
        a: &CudaBuffer<bool>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::Any, AccSpec::INT, a, &la.to_dim::<IxD>()?, axes, false)
    }
}

impl<T, D> OpCountNonZeroAPI<T, D> for DeviceCuda
where
    Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + DeviceToCpuAPI<usize>,
    // Complex predicates compare components; half predicates load through float.
    T: CudaDType + CudaEqCmp + num::Zero,
    D: DimAPI,
{
    type TOut = usize;

    fn count_nonzero_all(&self, a: &CudaBuffer<T>, la: &Layout<D>) -> Result<usize> {
        reduce_all_impl(self, UnaryOp::CountNonZero, AccSpec::U64, a, &la.to_dim::<IxD>()?, 0usize)
    }

    fn count_nonzero_axes(
        &self,
        a: &CudaBuffer<T>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::CountNonZero, AccSpec::U64, a, &la.to_dim::<IxD>()?, axes, 0usize)
    }
}

impl<D> OpSumBoolAPI<D> for DeviceCuda
where
    Self: DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + DeviceToCpuAPI<usize>,
    D: DimAPI,
{
    fn sum_all(&self, a: &CudaBuffer<bool>, la: &Layout<D>) -> Result<usize> {
        // Same row as `count_nonzero`: for a `bool`, "nonzero" is "true".
        reduce_all_impl(self, UnaryOp::CountNonZero, AccSpec::U64, a, &la.to_dim::<IxD>()?, 0usize)
    }

    fn sum_axes(
        &self,
        a: &CudaBuffer<bool>,
        la: &Layout<D>,
        axes: &[isize],
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>, Layout<IxD>)> {
        reduce_axes_impl(self, UnaryOp::CountNonZero, AccSpec::U64, a, &la.to_dim::<IxD>()?, axes, 0usize)
    }
}

/* #region var / std */

/// `var`/`std`: a two-slot fold, so they live in [`super::kernels::reduce_pair`] rather than in the
/// single-accumulator table above.
///
/// The pair is `(Σx, Σx²)` and the writer forms `Σx²/n − (Σx/n)²`, which is the CPU's one-pass
/// formula (`device_cpu_serial/reduction.rs`: `acc_2/size − mean*mean`). Both slots are `T`; the
/// second carries `|x|²` with an exactly zero imaginary part for a complex `T`, and the output is
/// `T::Real`, as on the CPU. For a real `T` the two coincide.
///
/// Complex operands are supported: the writer uses `rstsr_cabs2` and `rstsr_cdiv_count`, and the
/// accumulator stays `T`, so the complex shuffle is a struct move. `l2_norm`'s real-only
/// restriction is its own.
///
/// `NaN` is the empty-input fill, matching the CPU: with `n = 0` the formula is `0/0 − 0`.
/// Applies the var/std `correction` factor to a finished pair reduction.
///
/// The device owns the factor and the `f64 -> T` conversion, so the tensor tier needs no element
/// bound for `correction: None`.
fn scale_pair_output<T>(
    device: &DeviceCuda,
    raw: Storage<DataOwned<CudaBuffer<T>>, T, DeviceCuda>,
    layout: Layout<IxD>,
    factor: T,
) -> Result<(Storage<DataOwned<CudaBuffer<T>>, T, DeviceCuda>, Layout<IxD>)>
where
    T: CudaDType,
    DeviceCuda: DeviceCreationAnyAPI<T>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + OpMulAPI<T, T, T, IxD>,
{
    let mut out = device.uninit_impl(layout.bounds_index()?.1)?;
    <DeviceCuda as OpMulAPI<T, T, T, IxD>>::op_mutc_numa_refb(
        device,
        out.raw_mut(),
        &layout,
        factor,
        raw.raw(),
        &layout,
    )?;
    // SAFETY: the scalar multiply wrote every element of `layout`, which covers the fresh
    // allocation exactly.
    let out = unsafe { <DeviceCuda as DeviceCreationAnyAPI<T>>::assume_init_impl(out) }?;
    Ok((out, layout))
}

macro_rules! impl_var_std {
    ($tr:ident, $op:expr, $all:ident, $axes:ident, $is_std:literal) => {
        impl<T, D> $tr<T, D> for DeviceCuda
        where
            Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
                + DeviceRawAPI<T::Real, Raw = CudaBuffer<T::Real>>
                + DeviceRawAPI<MaybeUninit<T::Real>, Raw = CudaBuffer<MaybeUninit<T::Real>>>
                + DeviceCreationAnyAPI<T::Real>
                + DeviceToCpuAPI<T::Real>
                + OpMulAPI<T::Real, T::Real, T::Real, IxD>,
            // Both slots accumulate in `T` -- the second one holds `|x|²` with an exactly zero
            // imaginary part -- and the result is the real part, as on the CPU. For a real `T`
            // the two coincide, which is the old behaviour unchanged.
            T: CudaDType + ReduceAcc + ComplexFloat,
            T::Real: CudaDType + CudaArith + num::Float,
            D: DimAPI,
        {
            type TOut = T::Real;

            fn $all(&self, a: &CudaBuffer<T>, la: &Layout<D>, correction: Option<f64>) -> Result<T::Real> {
                let fill = T::Real::nan();
                let value = reduce_pair_all_impl::<T, T, T::Real>(self, $op, a, &la.to_dim::<IxD>()?, fill)?;
                Ok(match correction {
                    Some(correction) => {
                        let factor = var_correction_factor(la.size(), correction, $is_std);
                        value * <T::Real as num::NumCast>::from(factor).unwrap()
                    },
                    None => value,
                })
            }

            fn $axes(
                &self,
                a: &CudaBuffer<T>,
                la: &Layout<D>,
                axes: &[isize],
                correction: Option<f64>,
            ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<Self::TOut>>::Raw>, Self::TOut, Self>, Layout<IxD>)>
            {
                let fill = T::Real::nan();
                let (raw, layout) =
                    reduce_pair_axes_impl::<T, T, T::Real>(self, $op, a, &la.to_dim::<IxD>()?, axes, fill)?;
                match correction {
                    Some(correction) => {
                        let (layout_axes, _) = la.dim_split_axes(axes)?;
                        let factor = var_correction_factor(layout_axes.size(), correction, $is_std);
                        scale_pair_output(self, raw, layout, <T::Real as num::NumCast>::from(factor).unwrap())
                    },
                    None => Ok((raw, layout)),
                }
            }
        }
    };
}

impl_var_std!(OpVarAPI, PairOp::Var, var_all, var_axes, false);
impl_var_std!(OpStdAPI, PairOp::Std, std_all, std_axes, true);

/// `var_axes_dtype`/`std_axes_dtype`: the same pair fold with an **explicit accumulator type**.
///
/// The kernel already carries three type names (`@TIN@`, `@TACC@`, `@TOUT@`) and casts the element
/// into the real-float accumulator on every fold, which is exactly `into_cast` on the CPU side.
macro_rules! impl_var_std_dtype {
    ($tr:ident, $op:expr, $axes:ident, $is_std:literal) => {
        impl<T, TOut, D> $tr<T, TOut, D> for DeviceCuda
        where
            Self: DeviceRawAPI<T, Raw = CudaBuffer<T>>
                + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
                + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
                + DeviceCreationAnyAPI<TOut>
                + OpMulAPI<TOut, TOut, TOut, IxD>,
            T: CudaDType + DTypeCastAPI<TOut>,
            // Variance and standard deviation retain a real-float output/accumulator.
            TOut: CudaDType + CudaReal + CudaArith + ReduceAcc + num::Float,
            D: DimAPI,
        {
            fn $axes(
                &self,
                a: &CudaBuffer<T>,
                la: &Layout<D>,
                axes: &[isize],
                correction: Option<f64>,
            ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<TOut>>::Raw>, TOut, Self>, Layout<IxD>)> {
                let fill = TOut::nan();
                let (raw, layout) =
                    reduce_pair_axes_impl::<T, TOut, TOut>(self, $op, a, &la.to_dim::<IxD>()?, axes, fill)?;
                match correction {
                    Some(correction) => {
                        let (layout_axes, _) = la.dim_split_axes(axes)?;
                        let factor = var_correction_factor(layout_axes.size(), correction, $is_std);
                        scale_pair_output(self, raw, layout, <TOut as num::NumCast>::from(factor).unwrap())
                    },
                    None => Ok((raw, layout)),
                }
            }
        }
    };
}

impl_var_std_dtype!(OpVarDtypeAPI, PairOp::Var, var_axes_dtype, false);
impl_var_std_dtype!(OpStdDtypeAPI, PairOp::Std, std_axes_dtype, true);

/// `*_axes` for the two-slot family: the shared prelude, then the pair launcher.
///
/// `TAcc` is the accumulator and `TOut` the output; they differ for a complex operand, whose
/// accumulator is the pair itself and whose output is its real part.
fn reduce_pair_axes_impl<TIn, TAcc, TOut>(
    device: &DeviceCuda,
    op: PairOp,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    axes: &[isize],
    empty_fill: TOut,
) -> Result<(Storage<DataOwned<CudaBuffer<TOut>>, TOut, DeviceCuda>, Layout<IxD>)>
where
    TIn: CudaDType,
    TAcc: CudaDType + ReduceAcc,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>,
{
    reduce_axes_setup_k(device, a, la, axes, empty_fill, |c, lc, a, las, plan| {
        reduce_pair_launch::<TIn, TAcc, TOut>(device, op, c, lc, a, las, plan)
    })
}

/// `*_all` for the two-slot family.
fn reduce_pair_all_impl<TIn, TAcc, TOut>(
    device: &DeviceCuda,
    op: PairOp,
    a: &CudaBuffer<TIn>,
    la: &Layout<IxD>,
    empty_fill: TOut,
) -> Result<TOut>
where
    TIn: CudaDType,
    TAcc: CudaDType + ReduceAcc,
    TOut: CudaDType,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>>
        + DeviceRawAPI<MaybeUninit<TOut>, Raw = CudaBuffer<MaybeUninit<TOut>>>
        + DeviceCreationAnyAPI<TOut>
        + DeviceToCpuAPI<TOut>,
{
    let axes: Vec<isize> = (0..la.ndim() as isize).collect();
    let (st, _lo) = reduce_pair_axes_impl::<TIn, TAcc, TOut>(device, op, a, la, &axes, empty_fill)?;
    let host: Vec<TOut> = DeviceToCpuAPI::<TOut>::to_cpu_vec::<DataOwned<CudaBuffer<TOut>>>(&st)?;
    match host.into_iter().next() {
        Some(v) => Ok(v),
        None => rstsr_raise!(InvalidValue, "{backend} reduce: full reduction produced no element"),
    }
}

/* #region allclose */

impl<TA, TB, TE, D> OpAllCloseAPI<TA, TB, TE, D> for DeviceCuda
where
    TA: Clone + CudaDType + DTypePromoteAPI<TB>,
    TB: Clone + CudaDType,
    <TA as DTypePromoteAPI<TB>>::Res: CudaDType + ExtNum<AbsOut: DTypeCastAPI<TE>>,
    TE: ExtFloat + Add<TE, Output = TE> + Mul<TE, Output = TE> + PartialOrd + Clone + CudaDType,
    D: DimAPI,
    Self: DeviceAPI<TA>
        + DeviceAPI<TB>
        + DeviceAPI<bool>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>,
{
    fn allclose_all(
        &self,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
        isclose_args: &IsCloseArgs<TE>,
    ) -> Result<bool> {
        if la.size() == 0 || lb.size() == 0 {
            rstsr_raise!(InvalidValue, "zero-size array is not supported for allclose")?;
        }
        // The kernel evaluates the promoted `isclose` predicate elementwise
        // (`kernels::exprs::isclose_all_expr` mirrors the CPU scalar) over
        // the broadcast layouts, so arbitrary strides are planned, not
        // compacted first.
        let IsCloseArgs { rtol, atol, equal_nan } = isclose_args.clone();
        crate::kernels::isclose::isclose_all_launch::<TA, TB, <TA as DTypePromoteAPI<TB>>::Res, TE>(
            self,
            a,
            &la.to_dim::<IxD>()?,
            b,
            &lb.to_dim::<IxD>()?,
            &rtol,
            &atol,
            equal_nan,
        )
    }

    fn allclose_axes(
        &self,
        _a: &CudaBuffer<TA>,
        _la: &Layout<D>,
        _b: &CudaBuffer<TB>,
        _lb: &Layout<D>,
        _axes: &[isize],
        _isclose_args: &IsCloseArgs<TE>,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<bool>>::Raw>, bool, Self>, Layout<IxD>)> {
        unimplemented!("This function (`allclose_axes`) is not planned to be implemented yet.");
    }
}

/* #endregion */

/* #endregion */
