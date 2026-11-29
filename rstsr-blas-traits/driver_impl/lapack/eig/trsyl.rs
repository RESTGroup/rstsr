use crate::lapack_ffi;
use crate::DeviceBLAS;
use duplicate::duplicate_item;
use num::complex::ComplexFloat;
use num::Complex;
use rstsr_blas_traits::prelude::*;
use rstsr_common::prelude_dev::*;

use rstsr_native_impl::prelude_dev::*;

use std::slice::{from_raw_parts, from_raw_parts_mut};

// no workspace, no query: `?TRSYL` takes the three operands, overwrites `C`
// with the scaled solution and returns `scale`

#[duplicate_item(
    T       fn_work       func_     ;
   [f32] [strsyl_work] [strsyl_];
   [f64] [dtrsyl_work] [dtrsyl_];
)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fn_work(
    order: FlagOrder,
    trana: char,
    tranb: char,
    isgn: blas_int,
    m: usize,
    n: usize,
    a: *const T,
    lda: usize,
    b: *const T,
    ldb: usize,
    c: *mut T,
    ldc: usize,
    scale: *mut T,
    info: *mut blas_int,
) -> blas_int {
    use lapack_ffi::lapack::func_;

    match order {
        ColMajor => {
            func_(
                &(trana as _),
                &(tranb as _),
                &isgn,
                &(m as _),
                &(n as _),
                a,
                &(lda as _),
                b,
                &(ldb as _),
                c,
                &(ldc as _),
                scale,
                info,
            );
            *info
        },
        RowMajor => {
            let lda_t = m.max(1);
            let ldb_t = n.max(1);
            let ldc_t = m.max(1);
            // Check the user-side leading dimensions (row-major strides:
            // `lda >= m`, `ldb >= n`, `ldc >= n`); Fortran (reference-LAPACK)
            // argument indices (LDA = 7, LDB = 9, LDC = 11)
            if lda < m {
                *info = -7;
                return *info;
            }
            if ldb < n {
                *info = -9;
                return *info;
            }
            if ldc < n {
                *info = -11;
                return *info;
            }
            // Allocate memory for temporary array(s)
            let mut a_t: Vec<T> = match uninitialized_vec(lda_t * m.max(1)) {
                Ok(a_t) => a_t,
                Err(_) => return -1011,
            };
            let mut b_t: Vec<T> = match uninitialized_vec(ldb_t * n.max(1)) {
                Ok(b_t) => b_t,
                Err(_) => return -1011,
            };
            let mut c_t: Vec<T> = match uninitialized_vec(ldc_t * n.max(1)) {
                Ok(c_t) => c_t,
                Err(_) => return -1011,
            };

            let a_slice = from_raw_parts(a, m * lda);
            let la = Layout::new_unchecked([m, m], [lda as isize, 1], 0);
            let la_t = Layout::new_unchecked([m, m], [1, lda_t as isize], 0);
            let b_slice = from_raw_parts(b, n * ldb);
            let lb = Layout::new_unchecked([n, n], [ldb as isize, 1], 0);
            let lb_t = Layout::new_unchecked([n, n], [1, ldb_t as isize], 0);
            let c_slice = from_raw_parts_mut(c, m * ldc);
            let lc = Layout::new_unchecked([m, n], [ldc as isize, 1], 0);
            let lc_t = Layout::new_unchecked([m, n], [1, ldc_t as isize], 0);
            // Transpose input matrices
            if orderchange_out_r2c_ix2_cpu_serial(&mut a_t, &la_t, a_slice, &la).is_err() {
                return -1011;
            }
            if orderchange_out_r2c_ix2_cpu_serial(&mut b_t, &lb_t, b_slice, &lb).is_err() {
                return -1011;
            }
            if orderchange_out_r2c_ix2_cpu_serial(&mut c_t, &lc_t, c_slice, &lc).is_err() {
                return -1011;
            }

            // Call LAPACK function
            func_(
                &(trana as _),
                &(tranb as _),
                &isgn,
                &(m as _),
                &(n as _),
                a_t.as_ptr(),
                &(lda_t as _),
                b_t.as_ptr(),
                &(ldb_t as _),
                c_t.as_mut_ptr(),
                &(ldc_t as _),
                scale,
                info,
            );
            // `info > 0` is a valid result (a singular pair; the scaled
            // solution is still computed): `C` is written back like LAPACKE
            if *info < 0 {
                return *info;
            }

            // Transpose output matrices
            if orderchange_out_c2r_ix2_cpu_serial(c_slice, &lc, &c_t, &lc_t).is_err() {
                return -1011;
            }
            *info
        },
    }
}

#[duplicate_item(
    T                fn_work       func_     ;
   [Complex<f32>] [ctrsyl_work] [ctrsyl_];
   [Complex<f64>] [ztrsyl_work] [ztrsyl_];
)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fn_work(
    order: FlagOrder,
    trana: char,
    tranb: char,
    isgn: blas_int,
    m: usize,
    n: usize,
    a: *const T,
    lda: usize,
    b: *const T,
    ldb: usize,
    c: *mut T,
    ldc: usize,
    scale: *mut <T as ComplexFloat>::Real,
    info: *mut blas_int,
) -> blas_int {
    use lapack_ffi::lapack::func_;

    match order {
        ColMajor => {
            func_(
                &(trana as _),
                &(tranb as _),
                &isgn,
                &(m as _),
                &(n as _),
                a as *const _,
                &(lda as _),
                b as *const _,
                &(ldb as _),
                c as *mut _,
                &(ldc as _),
                scale,
                info,
            );
            *info
        },
        RowMajor => {
            let lda_t = m.max(1);
            let ldb_t = n.max(1);
            let ldc_t = m.max(1);
            // Check the user-side leading dimensions (row-major strides:
            // `lda >= m`, `ldb >= n`, `ldc >= n`); Fortran (reference-LAPACK)
            // argument indices (LDA = 7, LDB = 9, LDC = 11)
            if lda < m {
                *info = -7;
                return *info;
            }
            if ldb < n {
                *info = -9;
                return *info;
            }
            if ldc < n {
                *info = -11;
                return *info;
            }
            // Allocate memory for temporary array(s)
            let mut a_t: Vec<T> = match uninitialized_vec(lda_t * m.max(1)) {
                Ok(a_t) => a_t,
                Err(_) => return -1011,
            };
            let mut b_t: Vec<T> = match uninitialized_vec(ldb_t * n.max(1)) {
                Ok(b_t) => b_t,
                Err(_) => return -1011,
            };
            let mut c_t: Vec<T> = match uninitialized_vec(ldc_t * n.max(1)) {
                Ok(c_t) => c_t,
                Err(_) => return -1011,
            };

            let a_slice = from_raw_parts(a, m * lda);
            let la = Layout::new_unchecked([m, m], [lda as isize, 1], 0);
            let la_t = Layout::new_unchecked([m, m], [1, lda_t as isize], 0);
            let b_slice = from_raw_parts(b, n * ldb);
            let lb = Layout::new_unchecked([n, n], [ldb as isize, 1], 0);
            let lb_t = Layout::new_unchecked([n, n], [1, ldb_t as isize], 0);
            let c_slice = from_raw_parts_mut(c, m * ldc);
            let lc = Layout::new_unchecked([m, n], [ldc as isize, 1], 0);
            let lc_t = Layout::new_unchecked([m, n], [1, ldc_t as isize], 0);
            // Transpose input matrices
            if orderchange_out_r2c_ix2_cpu_serial(&mut a_t, &la_t, a_slice, &la).is_err() {
                return -1011;
            }
            if orderchange_out_r2c_ix2_cpu_serial(&mut b_t, &lb_t, b_slice, &lb).is_err() {
                return -1011;
            }
            if orderchange_out_r2c_ix2_cpu_serial(&mut c_t, &lc_t, c_slice, &lc).is_err() {
                return -1011;
            }

            // Call LAPACK function
            func_(
                &(trana as _),
                &(tranb as _),
                &isgn,
                &(m as _),
                &(n as _),
                a_t.as_ptr() as *const _,
                &(lda_t as _),
                b_t.as_ptr() as *const _,
                &(ldb_t as _),
                c_t.as_mut_ptr() as *mut _,
                &(ldc_t as _),
                scale,
                info,
            );
            // `info > 0` is a valid result (a singular pair; the scaled
            // solution is still computed): `C` is written back like LAPACKE
            if *info < 0 {
                return *info;
            }

            // Transpose output matrices
            if orderchange_out_c2r_ix2_cpu_serial(c_slice, &lc, &c_t, &lc_t).is_err() {
                return -1011;
            }
            *info
        },
    }
}

#[duplicate_item(
    T       fn_work ;
   [f32] [strsyl_work];
   [f64] [dtrsyl_work];
)]
impl TRSYLDriverAPI<T> for DeviceBLAS {
    unsafe fn driver_trsyl(
        order: FlagOrder,
        trana: char,
        tranb: char,
        isgn: blas_int,
        m: usize,
        n: usize,
        a: *const T,
        lda: usize,
        b: *const T,
        ldb: usize,
        c: *mut T,
        ldc: usize,
        scale: *mut <T as ComplexFloat>::Real,
    ) -> blas_int {
        let mut info: blas_int = 0;
        fn_work(order, trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, scale, &mut info)
    }
}

#[duplicate_item(
    T                fn_work ;
   [Complex<f32>] [ctrsyl_work];
   [Complex<f64>] [ztrsyl_work];
)]
impl TRSYLDriverAPI<T> for DeviceBLAS {
    unsafe fn driver_trsyl(
        order: FlagOrder,
        trana: char,
        tranb: char,
        isgn: blas_int,
        m: usize,
        n: usize,
        a: *const T,
        lda: usize,
        b: *const T,
        ldb: usize,
        c: *mut T,
        ldc: usize,
        scale: *mut <T as ComplexFloat>::Real,
    ) -> blas_int {
        let mut info: blas_int = 0;
        fn_work(order, trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, scale, &mut info)
    }
}
