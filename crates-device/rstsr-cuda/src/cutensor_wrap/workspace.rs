//! The device workspace of the cuTENSOR execute calls.

use crate::buffer::CudaBuffer;
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::Arc;

/// An owning device workspace passed to the cuTENSOR execute calls.
///
/// `cuMemAlloc`-aligned (256 bytes), stream-ordered free on the allocation stream. cuTENSOR
/// documents the workspace as optional — "it is still recommended to provide some small workspace
/// (e.g., 128 MB)" — and non-GEMM `f64` contractions use 32-36 MiB of it. Every execute call of
/// this module must see a workspace at least as large as the plan's
/// `required_workspace` (the planning of [`crate::cutensor_wrap`] takes the workspace size as the
/// plan limit).
///
/// The default is the per-stream slot, lazily grown to the plan's requirement under
/// `CudaRuntimeFlags::workspace_policy`
/// (`CudaStreamObj::acquire_cutensor_workspace`, crate-visible);
/// `CutensorWorkspace` is for callers that want their own size or lifetime.
#[derive(Clone)]
pub struct CutensorWorkspace {
    buf: Arc<CudaBuffer<u8>>,
}

impl CutensorWorkspace {
    /// Fallible allocation of `bytes` on `stream` (the module has no panicking twin).
    pub fn new_f(stream: &Arc<CudaStreamObj>, bytes: usize) -> Result<Self> {
        Ok(Self { buf: Arc::new(CudaBuffer::new_f(stream, bytes)?) })
    }

    /// Wrap a per-stream slot buffer acquired from
    /// `CudaStreamObj::acquire_cutensor_workspace` (crate-visible).
    pub fn from_slot(buf: Arc<CudaBuffer<u8>>) -> Self {
        Self { buf }
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether the workspace is empty (zero bytes).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The allocation stream (owns the free ordering).
    pub fn alloc_stream(&self) -> Arc<CudaStreamObj> {
        self.buf.alloc_stream()
    }

    /// Device pointer for an execute call on `exec`, with the read-event guard handed back: the
    /// caller keeps it alive until after the launch, so a free on the allocation stream (a
    /// caller-owned workspace dropped right after the call) cannot race the kernel.
    pub(crate) fn ptr_on<'a>(
        &'a self,
        exec: &'a Arc<CudaStreamObj>,
    ) -> (*mut core::ffi::c_void, cudarc::driver::SyncOnDrop<'a>) {
        let (ptr, guard) = self.buf.read_ptr_on(exec);
        (ptr as *mut core::ffi::c_void, guard)
    }
}

impl core::fmt::Debug for CutensorWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CutensorWorkspace").field("len", &self.len()).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_mode::WorkspacePolicy;
    use cudarc::cutensor::sys;
    use rstsr_core::prelude::rt;

    fn device_or_skip() -> Option<DeviceCuda> {
        if !crate::registry::is_available() {
            eprintln!("skipping: no {} device visible", crate::backend::BACKEND);
            return None;
        }
        if !crate::cutensor_wrap::handle::libcutensor_available() {
            eprintln!("skipping: libcutensor is not loadable");
            return None;
        }
        Some(DeviceCuda::new(0))
    }

    #[test]
    fn workspace_allocates_on_hardware() {
        let Some(device) = device_or_skip() else { return };
        let ws = CutensorWorkspace::new_f(device.stream(), 1 << 20).expect("allocate 1 MiB");
        assert_eq!(ws.len(), 1 << 20);
        assert!(!ws.is_empty());
    }

    /// The per-stream slot: starts empty, a zero request never allocates, a smaller requirement
    /// reuses the cached buffer, a larger one grows it, and release resets it. Runs on a fresh
    /// stream, so it races nothing global.
    #[test]
    fn stream_slot_is_lazy_grow_only_and_resettable() {
        let Some(device) = device_or_skip() else { return };
        let stream = Arc::new(CudaStreamObj::new_f(&device).expect("fresh stream"));
        assert_eq!(stream.cutensor_workspace_bytes(), 0);
        let none = stream.acquire_cutensor_workspace(0, 64 << 20, true).expect("zero request");
        assert!(none.is_none(), "a zero request needs no buffer");
        assert_eq!(stream.cutensor_workspace_bytes(), 0);

        let one_mib = stream.acquire_cutensor_workspace(1 << 20, 64 << 20, true).expect("grow to 1 MiB");
        assert_eq!(one_mib.as_ref().map(|b| b.len()), Some(1 << 20));
        assert_eq!(stream.cutensor_workspace_bytes(), 1 << 20);
        let smaller = stream.acquire_cutensor_workspace(512 << 10, 64 << 20, true).expect("reuse");
        assert!(Arc::ptr_eq(smaller.as_ref().expect("cached"), one_mib.as_ref().expect("cached")));

        let two_mib = stream.acquire_cutensor_workspace(2 << 20, 64 << 20, true).expect("grow to 2 MiB");
        let grown = two_mib.as_ref().expect("cached").len();
        assert!((2 << 20..=(3 << 20)).contains(&grown), "2 MiB need, 1.5x headroom capped: {grown}");
        assert_eq!(stream.cutensor_workspace_bytes(), grown);
        stream.release_cutensor_workspace();
        assert_eq!(stream.cutensor_workspace_bytes(), 0);
    }

    /// `WorkspacePolicy::None` runs a contraction without allocating any stream workspace.
    #[test]
    fn workspace_policy_none_allocates_no_slot() {
        let Some(device) = device_or_skip() else { return };
        let device = device.with_workspace_policy(WorkspacePolicy::None);
        let (m, n, k) = (8_usize, 8_usize, 8_usize);
        let av: Vec<f64> = (0..m * k).map(|i| (i % 7) as f64 - 3.0).collect();
        let bv: Vec<f64> = (0..k * n).map(|i| (i % 5) as f64 - 2.0).collect();
        let dv: Vec<f64> = vec![0.0; m * n];
        let a = rt::asarray((av, &device)).into_shape([m, k]);
        let b = rt::asarray((bv, &device)).into_shape([k, n]);
        let mut d = rt::asarray((dv, &device)).into_shape([m, n]);
        let ident = sys::cutensorOperator_t::CUTENSOR_OP_IDENTITY;
        let result = crate::cutensor_wrap::contract(
            &device,
            a.view(),
            &[0, 1],
            ident,
            b.view(),
            &[1, 2],
            ident,
            None::<TensorView<'_, f64, DeviceCuda, IxD>>,
            d.view_mut(),
            &[0, 2],
            1.0f64,
            0.0f64,
            crate::cutensor_wrap::compute_desc::desc_64f().unwrap(),
            None,
        );
        match result {
            Ok(()) => {},
            // hipTensor on some devices (gfx1201 included) fails the baseline probe or rejects
            // the f64 descriptor with `ARCH_MISMATCH`; both are declines and leave the slot empty.
            #[cfg(rstsr_hip)]
            Err(err) => {
                let text = err.to_string();
                assert!(
                    text.contains("ARCH_MISMATCH") || text.contains("baseline f32 contraction plan probe failed"),
                    "unexpected failure: {text}"
                );
            },
            #[cfg(not(rstsr_hip))]
            Err(err) => panic!("contraction without workspace failed: {err}"),
        }
        assert_eq!(device.cutensor_workspace_bytes(), 0, "no stream workspace was allocated");
    }
}
