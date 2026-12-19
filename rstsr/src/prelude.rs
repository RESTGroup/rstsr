//! Facade prelude of rstsr: re-exports the `rstsr-core` prelude and the optional member crates,
//! grouped as `rstsr_traits`, `rstsr_structs`, `rstsr_funcs`, and `rstsr_macros` plus `rt`.

pub mod rstsr_traits {
    //! Re-exports the core API traits and, per enabled feature, the member crates' trait
    //! namespaces.
    pub use rstsr_core::prelude::rstsr_traits::*;
    #[cfg(feature = "linalg")]
    pub mod linalg {
        pub use rstsr_linalg_traits::prelude::rstsr_traits::*;
    }

    #[cfg(feature = "sci")]
    pub mod sci {
        pub use rstsr_sci_traits::prelude::rstsr_traits::*;
    }

    #[cfg(feature = "tblis")]
    pub mod tblis {
        pub use rstsr_tblis::prelude::rstsr_traits::*;
    }

    #[cfg(feature = "dlpack")]
    pub mod dlpack {
        pub use rstsr_cpu_dlpack::prelude::rstsr_traits::*;
    }

    #[cfg(feature = "cuda")]
    pub mod cuda {
        pub use rstsr_cuda::prelude::rstsr_traits::*;
    }

    #[cfg(feature = "hip")]
    pub mod hip {
        pub use rstsr_hip::prelude::rstsr_traits::*;
    }
}

pub mod rstsr_structs {
    //! Re-exports the core tensor, device, layout, and argument types, the member crates' type
    //! namespaces, and the optional BLAS device types and `DeviceBLAS` alias.
    pub use rstsr_core::prelude::rstsr_structs::*;
    #[cfg(feature = "linalg")]
    pub mod linalg {
        pub use rstsr_linalg_traits::prelude::rstsr_structs::*;
    }

    #[cfg(feature = "sci")]
    pub mod sci {
        pub use rstsr_sci_traits::prelude::rstsr_structs::*;
    }

    #[cfg(feature = "accelerate")]
    pub use rstsr_accelerate::DeviceAccelerate;
    #[cfg(feature = "aocl")]
    pub use rstsr_aocl::DeviceAOCL;
    #[cfg(feature = "blis")]
    pub use rstsr_blis::DeviceBLIS;
    #[cfg(feature = "kml")]
    pub use rstsr_kml::DeviceKML;
    #[cfg(feature = "mkl")]
    pub use rstsr_mkl::DeviceMKL;
    #[cfg(feature = "openblas")]
    pub use rstsr_openblas::DeviceOpenBLAS;

    #[cfg(all(
        feature = "openblas",
        not(feature = "mkl"),
        not(feature = "blis"),
        not(feature = "aocl"),
        not(feature = "kml"),
        not(feature = "accelerate")
    ))]
    pub type DeviceBLAS = DeviceOpenBLAS;
    #[cfg(all(
        not(feature = "openblas"),
        feature = "mkl",
        not(feature = "blis"),
        not(feature = "aocl"),
        not(feature = "kml"),
        not(feature = "accelerate")
    ))]
    pub type DeviceBLAS = DeviceMKL;
    #[cfg(all(
        not(feature = "openblas"),
        not(feature = "mkl"),
        feature = "blis",
        not(feature = "aocl"),
        not(feature = "kml"),
        not(feature = "accelerate")
    ))]
    pub type DeviceBLAS = DeviceBLIS;
    #[cfg(all(
        not(feature = "openblas"),
        not(feature = "mkl"),
        not(feature = "blis"),
        feature = "aocl",
        not(feature = "kml"),
        not(feature = "accelerate")
    ))]
    pub type DeviceBLAS = DeviceAOCL;
    #[cfg(all(
        not(feature = "openblas"),
        not(feature = "mkl"),
        not(feature = "blis"),
        not(feature = "aocl"),
        feature = "kml",
        not(feature = "accelerate")
    ))]
    pub type DeviceBLAS = DeviceKML;
    #[cfg(all(
        not(feature = "openblas"),
        not(feature = "mkl"),
        not(feature = "blis"),
        not(feature = "aocl"),
        not(feature = "kml"),
        feature = "accelerate"
    ))]
    pub type DeviceBLAS = DeviceAccelerate;

    #[cfg(feature = "dlpack")]
    pub mod dlpack {
        pub use rstsr_cpu_dlpack::prelude::rstsr_structs::*;
    }

    #[cfg(feature = "cuda")]
    pub mod cuda {
        pub use rstsr_cuda::prelude::rstsr_structs::*;
    }

    #[cfg(feature = "hip")]
    pub mod hip {
        pub use rstsr_hip::prelude::rstsr_structs::*;
    }
}

pub mod rstsr_funcs {
    //! Re-exports the core free functions and, per enabled feature, the member crates' free
    //! functions.
    pub use rstsr_core::prelude::rstsr_funcs::*;
    #[cfg(feature = "linalg")]
    pub mod linalg {
        pub use rstsr_linalg_traits::prelude::rstsr_funcs::*;
    }

    #[cfg(feature = "sci")]
    pub mod sci {
        pub use rstsr_sci_traits::prelude::rstsr_funcs::*;
    }

    #[cfg(feature = "tblis")]
    pub mod tblis {
        pub use rstsr_tblis::prelude::rstsr_funcs::*;
    }

    #[cfg(feature = "dlpack")]
    pub mod dlpack {
        pub use rstsr_cpu_dlpack::prelude::rstsr_funcs::*;
    }

    #[cfg(feature = "cuda")]
    pub mod cuda {
        pub use rstsr_cuda::prelude::rstsr_funcs::*;
    }

    #[cfg(feature = "hip")]
    pub mod hip {
        pub use rstsr_hip::prelude::rstsr_funcs::*;
    }
}

pub mod rstsr_macros {
    //! Re-exports the core macros, including `allclose!` and `tensor_from_nested!`.
    pub use rstsr_core::prelude::rstsr_macros::*;
}

// final re-exports
pub use rstsr_macros::*;
pub use rstsr_structs::*;
pub use rstsr_traits::*;

#[cfg(feature = "linalg")]
pub mod linalg {
    pub use rstsr_linalg_traits::prelude::rstsr_funcs::*;
    pub use rstsr_linalg_traits::prelude::rstsr_structs::*;
    pub use rstsr_linalg_traits::prelude::rstsr_traits::*;
}

#[cfg(feature = "sci")]
pub mod sci {
    pub use rstsr_sci_traits::prelude::rstsr_funcs::*;
    pub use rstsr_sci_traits::prelude::rstsr_mods::*;
    pub use rstsr_sci_traits::prelude::rstsr_structs::*;
    pub use rstsr_sci_traits::prelude::rstsr_traits::*;
}

#[cfg(feature = "tblis")]
pub mod tblis {
    pub use rstsr_tblis::prelude::rstsr_funcs::*;
    pub use rstsr_tblis::prelude::rstsr_traits::*;
}

#[cfg(feature = "dlpack")]
pub mod dlpack {
    pub use rstsr_cpu_dlpack::prelude::rstsr_funcs::*;
    pub use rstsr_cpu_dlpack::prelude::rstsr_structs::*;
    pub use rstsr_cpu_dlpack::prelude::rstsr_traits::*;
}

#[cfg(feature = "cuda")]
pub mod cuda {
    pub use rstsr_cuda::prelude::rstsr_funcs::*;
    pub use rstsr_cuda::prelude::rstsr_structs::*;
    pub use rstsr_cuda::prelude::rstsr_traits::*;

    pub mod linalg {
        pub use rstsr_cuda::prelude::linalg::*;
    }

    #[cfg(feature = "cutensor")]
    pub use rstsr_cuda::cutensor_wrap;
}

#[cfg(feature = "hip")]
pub mod hip {
    pub use rstsr_hip::prelude::rstsr_funcs::*;
    pub use rstsr_hip::prelude::rstsr_structs::*;
    pub use rstsr_hip::prelude::rstsr_traits::*;

    pub mod linalg {
        pub use rstsr_hip::prelude::linalg::*;
    }

    #[cfg(feature = "hiptensor")]
    pub use rstsr_hip::cutensor_wrap;
}

pub mod rt {
    //! Re-exports this prelude's traits, structs, functions, and macros, the member crate
    //! namespaces, the optional `blas` prelude, and the `Error` and `Result` aliases.
    pub use super::rstsr_funcs;
    pub use super::rstsr_macros;
    pub use super::rstsr_structs;
    pub use super::rstsr_traits;

    pub use super::rstsr_funcs::*;
    pub use super::rstsr_macros::*;
    pub use super::rstsr_structs::*;
    pub use super::rstsr_traits::*;

    #[cfg(feature = "linalg")]
    pub use super::linalg;

    #[cfg(feature = "sci")]
    pub use super::sci;

    #[cfg(feature = "tblis")]
    pub use super::tblis;

    #[cfg(feature = "dlpack")]
    pub use super::dlpack;

    #[cfg(feature = "cuda")]
    pub use super::cuda;

    #[cfg(feature = "hip")]
    pub use super::hip;

    #[cfg(feature = "use_blas_traits")]
    pub use rstsr_blas_traits::prelude as blas;

    pub use rstsr_core::prelude::rt::{Error, Result};
}
