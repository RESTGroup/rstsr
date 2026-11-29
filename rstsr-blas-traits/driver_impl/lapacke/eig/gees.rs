use crate::lapack_ffi;
use crate::DeviceBLAS;
use duplicate::duplicate_item;
use num::complex::ComplexFloat;
use num::{Complex, Zero};
use rstsr_blas_traits::prelude::*;
use rstsr_blas_traits::util::util_eig::pack_eigenvalues;
use rstsr_common::prelude::*;
use std::slice::from_raw_parts_mut;

// the fixed parts of the unsorted call: no sorting, no selection callback
#[duplicate_item(
    T    lapacke_func    ;
   [f32] [LAPACKE_sgees];
   [f64] [LAPACKE_dgees];
)]
impl GEESDriverAPI<T> for DeviceBLAS {
    unsafe fn driver_gees(
        order: FlagOrder,
        jobvs: char,
        n: usize,
        a: *mut T,
        lda: usize,
        w: *mut Complex<T>,
        vs: *mut T,
        ldvs: usize,
    ) -> blas_int {
        // real LAPACKE slots (WR/WI), assembled into the complex slot below
        let mut wr: Vec<T> = vec![<T as Zero>::zero(); n];
        let mut wi: Vec<T> = vec![<T as Zero>::zero(); n];
        let mut sdim: blas_int = 0;
        // LAPACKE checks `ldvs >= n` unconditionally (even with jobvs = 'N'):
        // a null VS is handed a scratch buffer of the checked leading dimension
        let vs_scratch = vs.is_null().then(|| vec![<T as Zero>::zero(); n.max(1) * n.max(1)]);
        let ptr_vs = vs_scratch.as_ref().map_or(vs, |v| v.as_ptr() as *mut T);
        let ldvs = if vs.is_null() { n.max(1) } else { ldvs };

        let info = lapack_ffi::lapacke::lapacke_func(
            order as _,
            jobvs as _,
            'N' as _,
            None,
            n as _,
            a,
            lda as _,
            &mut sdim,
            wr.as_mut_ptr(),
            wi.as_mut_ptr(),
            ptr_vs,
            ldvs as _,
        );
        if info != 0 {
            return info;
        }

        pack_eigenvalues(&wr, &wi, from_raw_parts_mut(w, n));
        info
    }
}

#[duplicate_item(
    T               lapacke_func    ;
   [Complex<f32>] [LAPACKE_cgees];
   [Complex<f64>] [LAPACKE_zgees];
)]
impl GEESDriverAPI<T> for DeviceBLAS {
    unsafe fn driver_gees(
        order: FlagOrder,
        jobvs: char,
        n: usize,
        a: *mut T,
        lda: usize,
        w: *mut Complex<<T as ComplexFloat>::Real>,
        vs: *mut T,
        ldvs: usize,
    ) -> blas_int {
        let mut sdim: blas_int = 0;
        // LAPACKE checks `ldvs >= n` unconditionally (even with jobvs = 'N'):
        // a null VS is handed a scratch buffer of the checked leading dimension
        let vs_scratch = vs.is_null().then(|| {
            let zero = Complex::new(<T as ComplexFloat>::Real::zero(), <T as ComplexFloat>::Real::zero());
            vec![zero; n.max(1) * n.max(1)]
        });
        let ptr_vs = vs_scratch.as_ref().map_or(vs, |v| v.as_ptr() as *mut T);
        let ldvs = if vs.is_null() { n.max(1) } else { ldvs };
        lapack_ffi::lapacke::lapacke_func(
            order as _,
            jobvs as _,
            'N' as _,
            None,
            n as _,
            a as *mut _,
            lda as _,
            &mut sdim,
            w as *mut _,
            ptr_vs as *mut _,
            ldvs as _,
        )
    }
}
