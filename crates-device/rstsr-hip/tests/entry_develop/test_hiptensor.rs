//! hipTensor baseline availability: the per-ordinal minimal f32 1x1 contraction plan probe,
//! and the clean `UnImplemented` refusal of the einsum/tensordot entries before any work.

use rstsr::prelude::*;
use rstsr_hip::compute_mode::{ComputeOpFamily, ComputePolicy, OutputType};
use rstsr_hip::cutensor_wrap::handle;
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;

use crate::host_nd;

fn gfx_of(ordinal: usize) -> String {
    use std::ffi::CStr;
    let props = rstsr_hip::hiprc::hip::result::device::get_properties(ordinal as i32).expect("device properties");
    // SAFETY: `gcnArchName` is a NUL-terminated device-property array.
    unsafe { CStr::from_ptr(props.gcnArchName.as_ptr()) }.to_string_lossy().into_owned()
}

fn small_f32() -> (Vec<f32>, Vec<f32>) {
    (vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0])
}

#[test]
fn hiptensor_baseline_probe_and_entries() {
    require_device!();
    let mut device = DeviceHip::new(0);
    device.set_default_order(RowMajor);
    let arch = gfx_of(0);
    let available = handle::is_available();
    let slot_available = device.ordinal_obj().cutensor().is_some();
    eprintln!("hiptensor baseline probe: ordinal=0 arch={arch} available={available} slot_available={slot_available}");
    assert_eq!(slot_available, available, "the ordinal slot is the probe result");
    if let Some(handle) = device.ordinal_obj().cutensor() {
        eprintln!("hiptensor loaded version {:?} on ordinal 0", handle.version());
    }

    let report = device.compute_capabilities();
    eprintln!(
        "hiptensor capability report: cutensor_version={:?} effective_f32_supported={}",
        report.cutensor_version,
        report.supports(ComputeOpFamily::Cutensor, OutputType::F32, ComputePolicy::Effective)
    );
    if available {
        assert!(report.cutensor_version.is_some(), "the capability report must carry the probed hipTensor version");
        assert!(
            report.supports(ComputeOpFamily::Cutensor, OutputType::F32, ComputePolicy::Effective),
            "the capability report must advertise Effective f32 support when the probe passes"
        );
        // The probe unexpectedly passed on this host: verify an exact small contraction
        // instead of treating a plan as proof of correct execution.
        eprintln!("hiptensor baseline probe passed on {arch}; checking an exact small contraction");
        let (a_vec, b_vec) = small_f32();
        let a = rt::asarray((a_vec, [2, 2].c(), &device)).into_dim::<IxD>();
        let b = rt::asarray((b_vec, [2, 2].c(), &device)).into_dim::<IxD>();
        let expected = vec![19.0f32, 22.0, 43.0, 50.0];
        let einsum = rstsr_hip::einsum::einsum_f("ij,jk->ik", [&a, &b], true, None).expect("einsum");
        assert_eq!(host_nd(&einsum), expected, "hipTensor einsum exact contraction");
        let tensordot = rstsr_hip::einsum::tensordot_f(&a, &b, 1).expect("tensordot");
        assert_eq!(host_nd(&tensordot), expected, "hipTensor tensordot exact contraction");
        return;
    }

    if arch.starts_with("gfx1201") {
        assert!(!available, "hipTensor baseline probe must fail on gfx1201");
    }
    assert!(
        report.cutensor_version.is_none(),
        "the capability report must not claim a hipTensor version when the probe fails"
    );
    for output in OutputType::ALL {
        for policy in ComputePolicy::ALL {
            assert!(
                !report.supports(ComputeOpFamily::Cutensor, output, policy),
                "hipTensor capability advertised for {output:?}/{policy:?} although the baseline probe failed"
            );
        }
    }

    let (a_vec, b_vec) = small_f32();
    let a = rt::asarray((a_vec, [2, 2].c(), &device)).into_dim::<IxD>();
    let b = rt::asarray((b_vec, [2, 2].c(), &device)).into_dim::<IxD>();
    let sentinel = vec![-7.0f32, -8.0, -9.0, -10.0];
    let mut out = rt::asarray((sentinel.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();
    assert_eq!(device.cutensor_workspace_bytes(), 0, "no hipTensor workspace before the refusal");

    let err = rstsr_hip::einsum::einsum_f("ij,jk->ik", [&a, &b], true, None).err().expect("einsum refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "einsum refusal: {err:?}");
    assert!(format!("{err}").contains("hiptensor"), "einsum refusal names the backend: {err}");

    let err = rstsr_hip::einsum::einsum_with_output_f("ij,jk->ik", [&a, &b], true, None, out.view_mut())
        .err()
        .expect("einsum_with_output refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "einsum_with_output refusal: {err:?}");
    assert_eq!(host_nd(&out), sentinel, "einsum_with_output refusal modified the output");

    let err = rstsr_hip::einsum::tensordot_f(&a, &b, 1).err().expect("tensordot refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "tensordot refusal: {err:?}");
    assert!(format!("{err}").contains("hiptensor"), "tensordot refusal names the backend: {err}");

    let err = rstsr_hip::einsum::tensordot_with_output_f(&a, &b, 1, out.view_mut())
        .err()
        .expect("tensordot_with_output refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "tensordot_with_output refusal: {err:?}");
    assert_eq!(host_nd(&out), sentinel, "tensordot_with_output refusal modified the output");
    assert_eq!(device.cutensor_workspace_bytes(), 0, "no hipTensor workspace after the refusal");
}
