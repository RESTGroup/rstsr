use crate::lapack_ffi;
use crate::DeviceBLAS;
use duplicate::duplicate_item;
use num::complex::ComplexFloat;
use num::{Complex, Zero};
use rstsr_blas_traits::prelude::*;
use rstsr_blas_traits::util::util_eig::pack_eigenvalues;
use rstsr_blas_traits::util::util_error::lwork_from_query;
use rstsr_common::prelude_dev::*;

use rstsr_native_impl::prelude_dev::*;

use std::slice::from_raw_parts_mut;

// the fixed parts of the unsorted call: no sorting, no selection callback,
// no sort workspace; SDIM is a dummy (0 when unsorted)
const SORT: char = 'N';

#[duplicate_item(
    T         fn_work       func_   ;
   [f32] [sgees_work] [sgees_];
   [f64] [dgees_work] [dgees_];
)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fn_work(
    order: FlagOrder,
    jobvs: char,
    n: usize,
    a: *mut T,
    lda: usize,
    wr: *mut T,
    wi: *mut T,
    vs: *mut T,
    ldvs: usize,
    work: *mut T,
    lwork: blas_int,
    info: *mut blas_int,
) -> blas_int {
    use lapack_ffi::lapack::func_;
    let mut sdim: blas_int = 0;

    match order {
        ColMajor => {
            func_(
                &(jobvs as _),
                &(SORT as _),
                None,
                &(n as _),
                a,
                &(lda as _),
                &mut sdim,
                wr,
                wi,
                vs,
                &(ldvs as _),
                work,
                &lwork,
                std::ptr::null_mut(),
                info,
            );
            *info
        },
        RowMajor => {
            let ncols_vs = if jobvs == 'V' { n } else { 1 };
            let lda_t = n.max(1);
            let ldvs_t = n.max(1);
            // Check leading dimension(s); Fortran (reference-LAPACK) argument indices
            if lda < n {
                *info = -6;
                return *info;
            }
            if ldvs < ncols_vs {
                *info = -11;
                return *info;
            }
            // Query optimal working array(s) size if requested
            if lwork == -1 {
                func_(
                    &(jobvs as _),
                    &(SORT as _),
                    None,
                    &(n as _),
                    a,
                    &(lda_t as _),
                    &mut sdim,
                    wr,
                    wi,
                    vs,
                    &(ldvs_t as _),
                    work,
                    &lwork,
                    std::ptr::null_mut(),
                    info,
                );
                return *info;
            }
            // Allocate memory for temporary array(s)
            let mut a_t: Vec<T> = match uninitialized_vec(lda_t * n.max(1)) {
                Ok(a_t) => a_t,
                Err(_) => return -1011,
            };
            let mut vs_t = if jobvs == 'V' {
                match uninitialized_vec(ldvs_t * n.max(1)) {
                    Ok(vs_t) => Some(vs_t),
                    Err(_) => return -1011,
                }
            } else {
                None
            };

            let a_slice = operand_slice_mut(a, n, n, lda);
            let la = Layout::new_unchecked([n, n], [lda as isize, 1], 0);
            let la_t = Layout::new_unchecked([n, n], [1, lda_t as isize], 0);
            // Transpose input matrices
            if orderchange_out_r2c_ix2_cpu_serial(&mut a_t, &la_t, a_slice, &la).is_err() {
                return -1011;
            }

            // Call LAPACK function
            func_(
                &(jobvs as _),
                &(SORT as _),
                None,
                &(n as _),
                a_t.as_mut_ptr(),
                &(lda_t as _),
                &mut sdim,
                wr,
                wi,
                vs_t.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()),
                &(ldvs_t as _),
                work,
                &lwork,
                std::ptr::null_mut(),
                info,
            );
            if *info != 0 {
                return *info;
            }

            // Transpose output matrices
            if orderchange_out_c2r_ix2_cpu_serial(a_slice, &la, &a_t, &la_t).is_err() {
                return -1011;
            }
            if let Some(vs_t) = vs_t {
                let vs_slice = operand_slice_mut(vs, n, n, ldvs);
                let lvs = Layout::new_unchecked([n, n], [ldvs as isize, 1], 0);
                let lvs_t = Layout::new_unchecked([n, n], [1, ldvs_t as isize], 0);
                if orderchange_out_c2r_ix2_cpu_serial(vs_slice, &lvs, &vs_t, &lvs_t).is_err() {
                    return -1011;
                }
            }
            *info
        },
    }
}

#[duplicate_item(
    T         fn_work       func_   ;
   [f32] [sgees_work] [sgees_];
   [f64] [dgees_work] [dgees_];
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
        // real LAPACK slots (WR/WI), assembled into the complex slot after the call
        let mut wr: Vec<T> = match uninitialized_vec(n.max(1)) {
            Ok(wr) => wr,
            Err(_) => return -1010,
        };
        let mut wi: Vec<T> = match uninitialized_vec(n.max(1)) {
            Ok(wi) => wi,
            Err(_) => return -1010,
        };

        // query optimal workspace size
        let mut info: blas_int = 0;
        let mut work_query: T = <T as Zero>::zero();
        let info_query = fn_work(
            order,
            jobvs,
            n,
            a,
            lda,
            wr.as_mut_ptr(),
            wi.as_mut_ptr(),
            vs,
            ldvs,
            &mut work_query,
            -1,
            &mut info,
        );
        if info_query != 0 {
            return info_query;
        }
        let Some(lwork) = lwork_from_query(work_query) else {
            return -1010;
        };

        // allocate memory for work array
        let mut work: Vec<T> = match uninitialized_vec(lwork) {
            Ok(work) => work,
            Err(_) => return -1010,
        };

        // call LAPACK routine (the return value carries the bridge sentinels)
        let info = fn_work(
            order,
            jobvs,
            n,
            a,
            lda,
            wr.as_mut_ptr(),
            wi.as_mut_ptr(),
            vs,
            ldvs,
            work.as_mut_ptr(),
            lwork as blas_int,
            &mut info,
        );
        if info != 0 {
            return info;
        }

        // assemble the complex slot
        pack_eigenvalues(&wr[..n], &wi[..n], from_raw_parts_mut(w, n));
        info
    }
}

#[duplicate_item(
    T                fn_work       func_   ;
   [Complex<f32>] [cgees_work] [cgees_];
   [Complex<f64>] [zgees_work] [zgees_];
)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fn_work(
    order: FlagOrder,
    jobvs: char,
    n: usize,
    a: *mut T,
    lda: usize,
    w: *mut T,
    vs: *mut T,
    ldvs: usize,
    work: *mut T,
    lwork: blas_int,
    rwork: *mut <T as ComplexFloat>::Real,
    info: *mut blas_int,
) -> blas_int {
    use lapack_ffi::lapack::func_;
    let mut sdim: blas_int = 0;

    match order {
        ColMajor => {
            func_(
                &(jobvs as _),
                &(SORT as _),
                None,
                &(n as _),
                a as *mut _,
                &(lda as _),
                &mut sdim,
                w as *mut _,
                vs as *mut _,
                &(ldvs as _),
                work as *mut _,
                &lwork,
                rwork as *mut _,
                std::ptr::null_mut(),
                info,
            );
            *info
        },
        RowMajor => {
            let ncols_vs = if jobvs == 'V' { n } else { 1 };
            let lda_t = n.max(1);
            let ldvs_t = n.max(1);
            // Check leading dimension(s); Fortran (reference-LAPACK) argument indices
            if lda < n {
                *info = -6;
                return *info;
            }
            if ldvs < ncols_vs {
                *info = -10;
                return *info;
            }
            // Query optimal working array(s) size if requested
            if lwork == -1 {
                func_(
                    &(jobvs as _),
                    &(SORT as _),
                    None,
                    &(n as _),
                    a as *mut _,
                    &(lda_t as _),
                    &mut sdim,
                    w as *mut _,
                    vs as *mut _,
                    &(ldvs_t as _),
                    work as *mut _,
                    &lwork,
                    rwork as *mut _,
                    std::ptr::null_mut(),
                    info,
                );
                return *info;
            }
            // Allocate memory for temporary array(s)
            let mut a_t: Vec<T> = match uninitialized_vec(lda_t * n.max(1)) {
                Ok(a_t) => a_t,
                Err(_) => return -1011,
            };
            let mut vs_t = if jobvs == 'V' {
                match uninitialized_vec(ldvs_t * n.max(1)) {
                    Ok(vs_t) => Some(vs_t),
                    Err(_) => return -1011,
                }
            } else {
                None
            };

            let a_slice = operand_slice_mut(a, n, n, lda);
            let la = Layout::new_unchecked([n, n], [lda as isize, 1], 0);
            let la_t = Layout::new_unchecked([n, n], [1, lda_t as isize], 0);
            // Transpose input matrices
            if orderchange_out_r2c_ix2_cpu_serial(&mut a_t, &la_t, a_slice, &la).is_err() {
                return -1011;
            }

            // Call LAPACK function
            func_(
                &(jobvs as _),
                &(SORT as _),
                None,
                &(n as _),
                a_t.as_mut_ptr() as *mut _,
                &(lda_t as _),
                &mut sdim,
                w as *mut _,
                vs_t.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()) as *mut _,
                &(ldvs_t as _),
                work as *mut _,
                &lwork,
                rwork as *mut _,
                std::ptr::null_mut(),
                info,
            );
            if *info != 0 {
                return *info;
            }

            // Transpose output matrices
            if orderchange_out_c2r_ix2_cpu_serial(a_slice, &la, &a_t, &la_t).is_err() {
                return -1011;
            }
            if let Some(vs_t) = vs_t {
                let vs_slice = operand_slice_mut(vs, n, n, ldvs);
                let lvs = Layout::new_unchecked([n, n], [ldvs as isize, 1], 0);
                let lvs_t = Layout::new_unchecked([n, n], [1, ldvs_t as isize], 0);
                if orderchange_out_c2r_ix2_cpu_serial(vs_slice, &lvs, &vs_t, &lvs_t).is_err() {
                    return -1011;
                }
            }
            *info
        },
    }
}

#[duplicate_item(
    T                fn_work       func_   ;
   [Complex<f32>] [cgees_work] [cgees_];
   [Complex<f64>] [zgees_work] [zgees_];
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
        // complex rwork: documented fixed size (no query), allocated before the work query
        let lrwork = n.max(1);
        let mut rwork: Vec<<T as ComplexFloat>::Real> = match uninitialized_vec(lrwork) {
            Ok(rwork) => rwork,
            Err(_) => return -1010,
        };

        // query optimal workspace size
        let mut info: blas_int = 0;
        let mut work_query: T = <T as Zero>::zero();
        let info_query =
            fn_work(order, jobvs, n, a, lda, w as *mut _, vs, ldvs, &mut work_query, -1, rwork.as_mut_ptr(), &mut info);
        if info_query != 0 {
            return info_query;
        }
        let Some(lwork) = lwork_from_query(work_query) else {
            return -1010;
        };

        // allocate memory for work array
        let mut work: Vec<T> = match uninitialized_vec(lwork) {
            Ok(work) => work,
            Err(_) => return -1010,
        };

        // call LAPACK routine
        fn_work(
            order,
            jobvs,
            n,
            a,
            lda,
            w as *mut _,
            vs,
            ldvs,
            work.as_mut_ptr(),
            lwork as blas_int,
            rwork.as_mut_ptr(),
            &mut info,
        )
    }
}
