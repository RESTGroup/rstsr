//! Basic storage type and trait definitions.

pub mod conversion;
pub mod creation;
pub mod data;
pub mod device;

pub mod exports {
    //! Re-exports of the storage types and traits.
    use super::*;

    pub use conversion::*;
    pub use creation::*;
    pub use data::*;
    pub use device::*;
}
