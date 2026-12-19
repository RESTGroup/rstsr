//! Device-level element-wise function application drivers; backing the map
//! functions of [`crate::tensor::map_elementwise`].

use crate::prelude_dev::*;
use core::mem::transmute;

/* #region op_func */

/// Applies `f` element-wise over two broadcast operands into the output buffer `c`.
///
/// See also [`crate::tensor::map_elementwise`].
pub fn op_mutc_refa_refb_func<DA, DB, DC, TA, TB, TC, B, F>(
    mut c: impl TensorViewMutAPI<Type = TC, Backend = B, Dim = DC>,
    a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    f: &mut F,
) -> Result<()>
where
    // dimension
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    B: DeviceAPI<TA> + DeviceAPI<TB> + DeviceAPI<TC>,
    // broadcast constraints
    DC: DimMaxAPI<DA, Max = DC> + DimMaxAPI<DB, Max = DC>,
    // operation constraints
    B: Op_MutC_RefA_RefB_API<TA, TB, TC, DC, F>,
    F: FnMut(&mut MaybeUninit<TC>, &TA, &TB),
{
    let (a, b, mut c) = (a.view(), b.view(), c.view_mut());
    rstsr_assert!(c.device().same_device(a.device()), DeviceMismatch)?;
    rstsr_assert!(c.device().same_device(b.device()), DeviceMismatch)?;
    // writing through a broadcast layout would alias elements
    rstsr_assert!(!c.layout().is_broadcasted(), InvalidLayout, "cannot write into broadcasted tensor")?;
    let lc = c.layout();
    let la = a.layout();
    let lb = b.layout();
    let default_order = c.device().default_order();
    // all layouts should be broadcastable to lc
    // we can first generate broadcasted shape, then check this
    let (lc_b, la_b) = broadcast_layout_to_first(lc, la, default_order)?;
    rstsr_assert_eq!(lc_b, *lc, InvalidLayout)?;
    let (lc_b, lb_b) = broadcast_layout_to_first(lc, lb, default_order)?;
    rstsr_assert_eq!(lc_b, *lc, InvalidLayout)?;
    // op provided by device
    let device = c.device().clone();
    // SAFETY: `Vec<TC>` -> `Vec<MaybeUninit<TC>>` reinterpretation (identical
    // layout); `c` is a writable output buffer.
    let c_raw_mut = unsafe {
        transmute::<&mut <B as DeviceRawAPI<TC>>::Raw, &mut <B as DeviceRawAPI<MaybeUninit<TC>>>::Raw>(c.raw_mut())
    };
    device.op_mutc_refa_refb_func(c_raw_mut, &lc_b, a.raw(), &la_b, b.raw(), &lb_b, f)
}

/// Applies `f` element-wise over two broadcast operands and returns the result.
///
/// See also [`crate::tensor::map_elementwise`].
pub fn op_refa_refb_func<DA, DB, DC, TA, TB, TC, B, F>(
    a: impl TensorViewAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    f: &mut F,
) -> Result<Tensor<TC, B, DC>>
where
    // dimension
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    B: DeviceAPI<TA> + DeviceAPI<TB> + DeviceAPI<TC>,
    // broadcast constraints
    DA: DimMaxAPI<DB, Max = DC>,
    // operation constraints
    B: Op_MutC_RefA_RefB_API<TA, TB, TC, DC, F>,
    B: DeviceCreationAnyAPI<TC>,
    F: FnMut(&mut MaybeUninit<TC>, &TA, &TB),
{
    let (a, b) = (a.view(), b.view());
    rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
    let la = a.layout();
    let lb = b.layout();
    let default_order = a.device().default_order();
    let (la_b, lb_b) = broadcast_layout(la, lb, default_order)?;
    // generate output layout
    let lc = match TensorIterOrder::default() {
        TensorIterOrder::C => la_b.shape().c(),
        TensorIterOrder::F => la_b.shape().f(),
        _ => get_layout_for_binary_op(&la_b, &lb_b, default_order)?,
    };
    // generate empty c
    let device = a.device();
    let mut storage_c = device.uninit_impl(lc.bounds_index()?.1)?;
    // add provided by device
    device.op_mutc_refa_refb_func(storage_c.raw_mut(), &lc, a.raw(), &la_b, b.raw(), &lb_b, f)?;
    // return tensor
    // SAFETY: `op_mutc_refa_refb_func` above wrote every element of `lc`, covering
    // the fresh `storage_c` exactly.
    let storage_c = unsafe { B::assume_init_impl(storage_c) }?;
    Tensor::new_f(storage_c, lc)
}

/// Applies `f` element-wise over one operand into the output buffer `a`.
///
/// See also [`crate::tensor::map_elementwise`].
pub fn op_muta_refb_func<DA, DB, TA, TB, B, F>(
    mut a: impl TensorViewMutAPI<Type = TA, Backend = B, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = B, Dim = DB>,
    f: &mut F,
) -> Result<()>
where
    // dimension
    DA: DimAPI,
    DB: DimAPI,
    B: DeviceAPI<TA> + DeviceAPI<TB>,
    // broadcast constraints
    DA: DimMaxAPI<DB, Max = DA>,
    // operation constraints
    B: Op_MutA_RefB_API<TA, TB, DA, F>,
    F: FnMut(&mut MaybeUninit<TA>, &TB),
{
    let (b, mut a) = (b.view(), a.view_mut());
    rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
    // writing through a broadcast layout would alias elements
    rstsr_assert!(!a.layout().is_broadcasted(), InvalidLayout, "cannot write into broadcasted tensor")?;
    let la = a.layout();
    let lb = b.layout();
    let default_order = a.device().default_order();
    // all layouts should be broadcastable to lc
    // we can first generate broadcasted shape, then check this
    let (la_b, lb_b) = broadcast_layout_to_first(la, lb, default_order)?;
    rstsr_assert_eq!(la_b, *la, InvalidLayout)?;
    // op provided by device
    let device = a.device().clone();
    // SAFETY: `Vec<TA>` -> `Vec<MaybeUninit<TA>>` reinterpretation (identical
    // layout); `a` is a writable buffer written in place.
    let a_raw_mut = unsafe {
        transmute::<&mut <B as DeviceRawAPI<TA>>::Raw, &mut <B as DeviceRawAPI<MaybeUninit<TA>>>::Raw>(a.raw_mut())
    };
    device.op_muta_refb_func(a_raw_mut, &la_b, b.raw(), &lb_b, f)
}

/// Applies `f` element-wise in place over the buffer `a`.
///
/// See also [`crate::tensor::map_elementwise`].
pub fn op_muta_func<T, D, B, F>(mut a: impl TensorViewMutAPI<Type = T, Backend = B, Dim = D>, f: &mut F) -> Result<()>
where
    D: DimAPI,
    B: DeviceAPI<T>,
    B: Op_MutA_API<T, D, F>,
    F: FnMut(&mut MaybeUninit<T>),
{
    let mut a = a.view_mut();
    // writing through a broadcast layout would alias elements
    rstsr_assert!(!a.layout().is_broadcasted(), InvalidLayout, "cannot write into broadcasted tensor")?;
    let la = a.layout().clone();
    let device = a.device().clone();
    // SAFETY: `Vec<TA>` -> `Vec<MaybeUninit<TA>>` reinterpretation (identical
    // layout); `a` is a writable buffer written in place.
    let a_raw_mut = unsafe {
        transmute::<&mut <B as DeviceRawAPI<T>>::Raw, &mut <B as DeviceRawAPI<MaybeUninit<T>>>::Raw>(a.raw_mut())
    };
    device.op_muta_func(a_raw_mut, &la, f)
}

/* #endregion */

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_op_mut_broadcast_err() {
        // a broadcast (stride-0) layout aliases elements; writing through it is
        // rejected instead of writing one element multiple times
        let device = DeviceCpuSerial::default();
        let a = arange((3.0, &device));
        let (storage, _) = a.clone().into_raw_parts();
        let mut t = Tensor::<f64, DeviceCpuSerial, Ix2>::new(storage, Layout::new([2, 3], [0, 1], 0).unwrap());
        let b = arange((6.0, &device)).into_shape([2, 3]).into_dim::<Ix2>();
        // unary in-place map
        assert!(op_muta_func(t.view_mut(), &mut |x: &mut MaybeUninit<f64>| unsafe {
            *x.assume_init_mut() += 1.0;
        })
        .is_err());
        // binary in-place map
        assert!(op_muta_refb_func(t.view_mut(), b.view(), &mut |x: &mut MaybeUninit<f64>, y: &f64| unsafe {
            *x.assume_init_mut() += *y;
        })
        .is_err());
        // map into a broadcasted output
        let (storage_c, _) = a.into_raw_parts();
        let mut c = Tensor::<f64, DeviceCpuSerial, Ix2>::new(storage_c, Layout::new([2, 3], [0, 1], 0).unwrap());
        assert!(op_mutc_refa_refb_func(
            c.view_mut(),
            b.view(),
            b.view(),
            &mut |x: &mut MaybeUninit<f64>, _y: &f64, _z: &f64| {
                x.write(0.0);
            },
        )
        .is_err());
    }
}
