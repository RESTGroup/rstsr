//! Compute descriptors keyed by the **output** dtype (the matmul convention):
//! one enum per output family, one flags field per family, so a mode cannot
//! be set for a family the call does not use.
//!
//! Variants are cuTENSOR's descriptor names, the count-first compensated ones
//! spelled format-first (`TF32x3` for `3XTF32`); the trace prints the library's spelling.
//!
//! The descriptor is the *minimum* accuracy guarantee of the internal
//! arithmetic. A variant the output type cannot serve by cuTENSOR's own
//! table, or whose descriptor symbol the loaded library lacks (an older
//! `libcutensor`), resolves to the strict descriptor — the matmul precedent
//! "a mode the triple cannot serve resolves to the default". A descriptor the
//! *hardware* still declines at plan time (e.g. `INT8x8` off Hopper) is
//! the executor's strict retry, not a resolution failure.
//!
//! Precedence of the settings: the flags field read here is the device's
//! resolved flag (a pinned device override wins over the process default);
//! a future per-call `_with_mode` entry would override both.

use crate::cutensor_wrap::compute_desc;
use crate::cutensor_wrap::CutensorDType;
use crate::flags::CudaRuntimeFlags;
use crate::prelude_dev::*;
use cudarc::cutensor::sys;
use num::Complex;

/// Compute descriptors of the `f32` / `Complex<f32>` output family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CutensorCompute32F {
    /// Plain fp32 products and sums; the strict choice (no tensor cores).
    #[default]
    F32,
    /// TensorFloat-32 products, fp32 accumulate (Ampere+).
    TF32,
    /// Three TF32 products per fp32 multiply, near-fp32 accuracy (cuTENSOR `3XTF32`).
    TF32x3,
    /// Bfloat16 products per fp32 multiply (fastest, least accurate; cuTENSOR `16BF`).
    BF16,
    /// Half products per fp32 multiply (cuTENSOR `16F`).
    F16,
    /// Two fp16 values per fp32 multiply (Blackwell+; cuTENSOR `4X16F`).
    F16x4,
    /// Three bf16 values per fp32 multiply, 23 mantissa bits (Hopper+; cuTENSOR `9X16BF`).
    BF16x9,
}

/// The short name of a resolved descriptor, for the einsum trace line:
/// resolved against the loaded library's own exports; "unknown" when none of
/// the known descriptors matches (or the library cannot resolve any).
pub(crate) fn descriptor_name(compute: sys::cutensorComputeDescriptor_t) -> &'static str {
    use crate::cutensor_wrap::compute_desc as cd;
    let same =
        |f: fn() -> Result<sys::cutensorComputeDescriptor_t>| f().map(|d| std::ptr::eq(d, compute)).unwrap_or(false);
    if same(cd::desc_32f) {
        "32F"
    } else if same(cd::desc_tf32) {
        "TF32"
    } else if same(cd::desc_3xtf32) {
        "3XTF32"
    } else if same(cd::desc_16f) {
        "16F"
    } else if same(cd::desc_16bf) {
        "16BF"
    } else if same(cd::desc_4x16f) {
        "4X16F"
    } else if same(cd::desc_9x16bf) {
        "9X16BF"
    } else if same(cd::desc_8xint8) {
        "8XINT8"
    } else if same(cd::desc_64f) {
        "64F"
    } else {
        "unknown"
    }
}

impl CutensorCompute32F {
    /// The descriptor for a real (`f32`) output.
    pub fn descriptor_real(self) -> Result<sys::cutensorComputeDescriptor_t> {
        let strict = compute_desc::desc_32f();
        match self {
            Self::F32 => strict,
            Self::TF32 => compute_desc::desc_tf32().or(strict),
            Self::TF32x3 => compute_desc::desc_3xtf32().or(strict),
            Self::BF16 => compute_desc::desc_16bf().or(strict),
            Self::F16 => compute_desc::desc_16f().or(strict),
            Self::F16x4 => compute_desc::desc_4x16f().or(strict),
            Self::BF16x9 => compute_desc::desc_9x16bf().or(strict),
        }
    }

    /// The descriptor for a complex (`c32`) output: the half-width product
    /// modes are not in the library's table for complex storage and resolve
    /// to the strict `F32`.
    pub fn descriptor_complex(self) -> Result<sys::cutensorComputeDescriptor_t> {
        match self {
            Self::BF16 | Self::F16 | Self::F16x4 => compute_desc::desc_32f(),
            other => other.descriptor_real(),
        }
    }
}

/// Compute descriptors of the `f64` / `Complex<f64>` output family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CutensorCompute64F {
    /// Plain fp64 (FP64 tensor cores, Ampere+); the strict choice.
    #[default]
    F64,
    /// fp32 accumulate (no tensor cores either).
    F32,
    /// INT8-based fp64 emulation (cuTENSOR `8XINT8`, Hopper+; declined by older hardware
    /// at plan, where the executor retries the strict descriptor once).
    INT8x8,
}

impl CutensorCompute64F {
    /// The compute descriptor of this mode.
    pub fn descriptor(self) -> Result<sys::cutensorComputeDescriptor_t> {
        let strict = compute_desc::desc_64f();
        match self {
            Self::F64 => strict,
            Self::F32 => compute_desc::desc_32f().or(strict),
            Self::INT8x8 => compute_desc::desc_8xint8().or(strict),
        }
    }
}

/// An output type with a cuTENSOR compute-mode family: [`Self::Mode`] is the
/// enum the flags carry for it (the matmul `CudaMatMulMode` shape).
pub trait CutensorComputeMode: CutensorDType {
    /// The compute-mode enum of this output type's family.
    type Mode: Copy + core::fmt::Debug;

    /// The mode this output type resolves to under `flags`.
    fn cutensor_mode(flags: &CudaRuntimeFlags) -> Self::Mode;

    /// The cuTENSOR compute descriptor of `mode` (the accuracy floor this
    /// call runs at).
    fn cutensor_descriptor(mode: Self::Mode) -> Result<sys::cutensorComputeDescriptor_t>;

    /// The strict descriptor of this output family (the executor's fallback
    /// when the resolved mode is declined by the hardware at plan time).
    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t>;
}

impl CutensorComputeMode for f32 {
    type Mode = CutensorCompute32F;

    fn cutensor_mode(flags: &CudaRuntimeFlags) -> Self::Mode {
        flags.cutensor_compute_32f
    }

    fn cutensor_descriptor(mode: Self::Mode) -> Result<sys::cutensorComputeDescriptor_t> {
        mode.descriptor_real()
    }

    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_32f()
    }
}

impl CutensorComputeMode for Complex<f32> {
    type Mode = CutensorCompute32F;

    fn cutensor_mode(flags: &CudaRuntimeFlags) -> Self::Mode {
        flags.cutensor_compute_32f
    }

    fn cutensor_descriptor(mode: Self::Mode) -> Result<sys::cutensorComputeDescriptor_t> {
        mode.descriptor_complex()
    }

    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_32f()
    }
}

impl CutensorComputeMode for f64 {
    type Mode = CutensorCompute64F;

    fn cutensor_mode(flags: &CudaRuntimeFlags) -> Self::Mode {
        flags.cutensor_compute_64f
    }

    fn cutensor_descriptor(mode: Self::Mode) -> Result<sys::cutensorComputeDescriptor_t> {
        mode.descriptor()
    }

    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_64f()
    }
}

impl CutensorComputeMode for Complex<f64> {
    type Mode = CutensorCompute64F;

    fn cutensor_mode(flags: &CudaRuntimeFlags) -> Self::Mode {
        flags.cutensor_compute_64f
    }

    fn cutensor_descriptor(mode: Self::Mode) -> Result<sys::cutensorComputeDescriptor_t> {
        mode.descriptor()
    }

    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_64f()
    }
}

impl CutensorComputeMode for half::f16 {
    type Mode = ();

    fn cutensor_mode(_flags: &CudaRuntimeFlags) -> Self::Mode {}

    fn cutensor_descriptor((): Self::Mode) -> Result<sys::cutensorComputeDescriptor_t> {
        // The only descriptor the library's table lists for half storage.
        compute_desc::desc_32f()
    }

    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_32f()
    }
}

impl CutensorComputeMode for half::bf16 {
    type Mode = ();

    fn cutensor_mode(_flags: &CudaRuntimeFlags) -> Self::Mode {}

    fn cutensor_descriptor((): Self::Mode) -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_32f()
    }

    fn cutensor_strict() -> Result<sys::cutensorComputeDescriptor_t> {
        compute_desc::desc_32f()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Resolution is total: with the library every mode resolves, without it
    /// every mode errors — never a panic (the descriptor accessors' contract).
    #[test]
    fn resolution_never_panics() {
        for m in [
            CutensorCompute32F::F32,
            CutensorCompute32F::TF32,
            CutensorCompute32F::TF32x3,
            CutensorCompute32F::BF16,
            CutensorCompute32F::F16,
            CutensorCompute32F::F16x4,
            CutensorCompute32F::BF16x9,
        ] {
            let _ = m.descriptor_real();
            let _ = m.descriptor_complex();
        }
        for m in [CutensorCompute64F::F64, CutensorCompute64F::F32, CutensorCompute64F::INT8x8] {
            let _ = m.descriptor();
        }
        let _ = <half::f16 as CutensorComputeMode>::cutensor_descriptor(());
        let _ = <half::bf16 as CutensorComputeMode>::cutensor_descriptor(());
    }

    /// The mode each output family reads.
    #[test]
    fn mode_read_from_the_family_field() {
        let flags = CudaRuntimeFlags {
            cutensor_compute_32f: CutensorCompute32F::TF32,
            cutensor_compute_64f: CutensorCompute64F::INT8x8,
            ..CudaRuntimeFlags::default()
        };
        assert_eq!(<f32 as CutensorComputeMode>::cutensor_mode(&flags), CutensorCompute32F::TF32);
        assert_eq!(<Complex<f32> as CutensorComputeMode>::cutensor_mode(&flags), CutensorCompute32F::TF32);
        assert_eq!(<f64 as CutensorComputeMode>::cutensor_mode(&flags), CutensorCompute64F::INT8x8);
        assert_eq!(<Complex<f64> as CutensorComputeMode>::cutensor_mode(&flags), CutensorCompute64F::INT8x8);
        assert_eq!(<half::f16 as CutensorComputeMode>::cutensor_mode(&flags), ());
    }

    /// The complex output downgrades exactly the half-width product modes.
    #[test]
    fn complex_downgrade_table() {
        let downgrades = [CutensorCompute32F::BF16, CutensorCompute32F::F16, CutensorCompute32F::F16x4];
        for m in downgrades {
            // Without hardware both resolve-or-error identically; the table is
            // exercised on hardware in tests/entry_develop/test_einsum.rs.
            let _ = m.descriptor_complex();
        }
    }
}
