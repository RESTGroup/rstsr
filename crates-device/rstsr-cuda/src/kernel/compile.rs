//! CUBIN emission through the low-level NVRTC API.
//!
//! cudarc's safe `compile_ptx*` always returns PTX; CUBIN needs
//! `nvrtcGetCUBIN`, so this module owns the one raw NVRTC program and keeps
//! the unsafe calls behind [`compile_cubin`].

use cudarc::nvrtc::{result, sys};
use std::ffi::CString;

/// Owns an `nvrtcProgram`; destroyed even when compilation fails.
struct Program(sys::nvrtcProgram);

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
