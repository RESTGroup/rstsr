//! The CUDA-side RTC machinery: CUBIN emission through the low-level NVRTC
//! API and the supported-arch query.
//!
//! cudarc's safe `compile_ptx*` always returns PTX; CUBIN needs
//! `nvrtcGetCUBIN`, so this module owns every raw NVRTC call: the program,
//! the version and supported-arch queries, and the unsafe calls behind safe
//! helpers.
//!
//! [HIP] hipRTC has no CUBIN/PTX split (one `hiprtcGetCode*` returning an ELF
//! code object) and no supported-arch query, and its compile needs the
//! structured `CompileOptions` (Clang spellings), so everything here is
//! CUDA-only; the HIP crate compiles through `compile_ptx_with_opts` in
//! `kernel.rs` and keeps only [`nvrtc_version`].

#[cfg(rstsr_hip)]
use cudarc::nvrtc::sys;
#[cfg(not(rstsr_hip))]
use cudarc::nvrtc::{result, sys};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
#[cfg(not(rstsr_hip))]
use std::ffi::CString;
use std::sync::OnceLock;

/// NVRTC's `major.minor`, cached; `"unknown"` when the query fails.
pub(crate) fn nvrtc_version() -> &'static str {
    static VERSION: OnceLock<String> = OnceLock::new();
    VERSION.get_or_init(|| {
        let (mut major, mut minor) = (0i32, 0i32);
        match unsafe { sys::nvrtcVersion(&mut major, &mut minor) }.result() {
            Ok(()) => format!("{major}.{minor}"),
            Err(_) => "unknown".to_string(),
        }
    })
}

/// NVRTC's supported arches (`10 * major + minor`), cached; `None` when the
/// query fails. [HIP] no hipRTC counterpart: always `None`.
#[cfg(not(rstsr_hip))]
pub(crate) fn supported_archs() -> Option<&'static [u32]> {
    static ARCHS: OnceLock<Option<Vec<u32>>> = OnceLock::new();
    ARCHS
        .get_or_init(|| {
            let mut count = 0i32;
            unsafe { sys::nvrtcGetNumSupportedArchs(&mut count) }.result().ok()?;
            if count <= 0 {
                return None;
            }
            let mut raw = vec![0i32; count as usize];
            unsafe { sys::nvrtcGetSupportedArchs(raw.as_mut_ptr()) }.result().ok()?;
            Some(raw.into_iter().filter(|a| *a > 0).map(|a| a as u32).collect())
        })
        .as_deref()
}

/// Owns an `nvrtcProgram`; destroyed even when compilation fails.
#[cfg(not(rstsr_hip))]
struct Program(sys::nvrtcProgram);

#[cfg(not(rstsr_hip))]
impl Drop for Program {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = result::destroy_program(self.0);
            }
        }
    }
}

/// Compile `source` for the real `sm_` target `arch` and return the CUBIN bytes.
#[cfg(not(rstsr_hip))]
pub(crate) fn compile_cubin(source: &str, arch: &str, options: &[String]) -> Result<Vec<u8>, String> {
    let source = CString::new(source).map_err(|_| "kernel source contains a NUL byte".to_string())?;
    let program = result::create_program(&source, None).map_err(|e| format!("nvrtcCreateProgram failed: {e:?}"))?;
    let program = Program(program);

    let mut options = options.to_vec();
    options.push(format!("--gpu-architecture={arch}"));
    unsafe { result::compile_program(program.0, &options) }
        .map_err(|e| format!("NVRTC compile failed ({e:?}){}", program_log(program.0)))?;

    let mut size = 0usize;
    unsafe { sys::nvrtcGetCUBINSize(program.0, &mut size) }
        .result()
        .map_err(|e| format!("nvrtcGetCUBINSize failed: {e:?}"))?;
    if size == 0 {
        return Err("NVRTC returned an empty CUBIN; the target must be a real sm_ arch".to_string());
    }

    let mut bytes = vec![0u8; size];
    unsafe { sys::nvrtcGetCUBIN(program.0, bytes.as_mut_ptr().cast()) }
        .result()
        .map_err(|e| format!("nvrtcGetCUBIN failed: {e:?}"))?;
    Ok(bytes)
}

#[cfg(not(rstsr_hip))]
fn program_log(prog: sys::nvrtcProgram) -> String {
    let log = match unsafe { result::get_program_log(prog) } {
        Ok(log) => log,
        Err(_) => return String::new(),
    };
    let bytes: Vec<u8> = log.into_iter().take_while(|&c| c != 0).map(|c| c as u8).collect();
    if bytes.is_empty() {
        String::new()
    } else {
        format!("\n{}", String::from_utf8_lossy(&bytes))
    }
}
