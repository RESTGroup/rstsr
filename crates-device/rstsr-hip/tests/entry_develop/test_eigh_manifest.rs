//! Complex f32 eigh regression on the shared manifest fixtures.
//!
//! The shared linalg body exercises the f64 and c64 fixtures; this file adds
//! the c32 standard and generalized cells on the same manifest fixtures.
//! The expected values are the SciPy fingerprints of the c32 manifest
//! fixtures; the tolerance is the c32 precision, not the c64 tolerance.

use num::Complex;
use rstsr::prelude::*;
use rstsr_hip::prelude::DeviceHip;
use rstsr_test_manifest::get_vec;

use crate::host_nd;

fn device() -> DeviceHip {
    let mut device = DeviceHip::default();
    device.set_default_order(RowMajor);
    device
}

fn leading_block<T: Copy>(flat: &[T], n: usize, full: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        out.extend_from_slice(&flat[i * full..i * full + n]);
    }
    out
}

fn fingerprint_f64(v: &[f32]) -> f64 {
    v.iter().enumerate().map(|(i, &x)| (i as f64).cos() * x as f64).sum()
}

fn assert_fp(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() < 5e-3, "{what}: actual {actual}, expected {expected}");
}

fn vabs_fp(v: &[Complex<f32>]) -> f64 {
    let mags: Vec<f32> = v.iter().map(|x| x.norm()).collect();
    fingerprint_f64(&mags)
}

#[test]
fn c32_standard_manifest_eigh_and_eigvalsh() {
    require_device!();
    let device = device();
    for order in [RowMajor, ColMajor] {
        let a = rt::asarray((get_vec::<Complex<f32>>('a'), [1024, 1024].c(), &device));
        let a = match order {
            RowMajor => a,
            ColMajor => a.into_contig(ColMajor),
        };
        let label = format!("c32 standard {order:?}");

        let (w, v) = rt::linalg::eigh(a.view()).into();
        assert_fp(fingerprint_f64(&host_nd(&w)), -100.79793765683786, &format!("{label} lower wfp"));
        assert_fp(vabs_fp(&host_nd(&v)), -7.450760887490087, &format!("{label} lower vabsfp"));

        let (w, v) = rt::linalg::eigh((a.view(), Upper)).into();
        assert_fp(fingerprint_f64(&host_nd(&w)), -103.99104726839553, &format!("{label} upper wfp"));
        assert_fp(vabs_fp(&host_nd(&v)), -12.184958646021474, &format!("{label} upper vabsfp"));

        let w = rt::linalg::eigvalsh(a.view());
        assert_fp(fingerprint_f64(&host_nd(&w)), -100.79793765683786, &format!("{label} eigvalsh lower wfp"));
        let w = rt::linalg::eigvalsh((a.view(), Upper));
        assert_fp(fingerprint_f64(&host_nd(&w)), -103.99104726839553, &format!("{label} eigvalsh upper wfp"));
    }
}

#[test]
fn c32_generalized_manifest_eigh_and_eigvalsh() {
    require_device!();
    let device = device();
    let a_vec = leading_block(&get_vec::<Complex<f32>>('a'), 128, 1024);
    let b_vec = leading_block(&get_vec::<Complex<f32>>('b'), 128, 1024);
    let cells = [
        (Lower, 1, "1 lower", 0.4455990033224694, 0.46118085497883676),
        (Upper, 1, "1 upper", 0.4754915818794737, 0.8277741437256618),
        (Lower, 2, "2 lower", 503.6185186672085, 0.24582779933514243),
        (Upper, 2, "2 upper", 605.6809702814601, -0.5159749239233271),
        (Lower, 3, "3 lower", 503.6185186672085, 4.642514518145261),
        (Upper, 3, "3 upper", 605.6809702814601, -21.39892118460316),
    ];
    for order in [RowMajor, ColMajor] {
        for (uplo, itype, name, wfp, vabsfp) in cells {
            let a = rt::asarray((a_vec.clone(), [128, 128].c(), &device));
            let b = rt::asarray((b_vec.clone(), [128, 128].c(), &device));
            let (a, b) = match order {
                RowMajor => (a, b),
                ColMajor => (a.into_contig(ColMajor), b.into_contig(ColMajor)),
            };
            let (w, v) = rt::linalg::eigh((a.view(), b.view(), uplo, itype)).into();
            let label = format!("c32 generalized {name} {order:?}");
            assert_fp(fingerprint_f64(&host_nd(&w)), wfp, &format!("{label} wfp"));
            assert_fp(vabs_fp(&host_nd(&v)), vabsfp, &format!("{label} vabsfp"));
        }
    }

    let a = rt::asarray((a_vec.clone(), [128, 128].c(), &device));
    let b = rt::asarray((b_vec.clone(), [128, 128].c(), &device));
    let w = rt::linalg::eigvalsh((a.view(), b.view()));
    assert_fp(fingerprint_f64(&host_nd(&w)), 0.4455990033224694, "c32 generalized eigvalsh lower");
    let w = rt::linalg::eigvalsh((a.view(), b.view(), Upper, 3));
    assert_fp(fingerprint_f64(&host_nd(&w)), 605.6809702814601, "c32 generalized eigvalsh upper 3");
}
