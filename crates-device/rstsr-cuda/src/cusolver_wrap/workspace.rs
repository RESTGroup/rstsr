//! The per-handle workspace-size cache.
//!
//! `cusolverDn<...>BufferSize` is a pure host call (measured 0.02–0.15 µs per
//! call on this toolkit), and the returned sizes depend on the routine, the
//! dtype, the dimension, the triangle and the math mode (the cuSOLVER
//! documentation names the math mode as an input of the size query). The cache
//! holds the sizes; the buffers themselves are allocated per call from the
//! driver pool, so a later slice of a stack skips only the query.

use std::collections::HashMap;
use std::sync::Mutex;

/// The cache key: everything the buffer-size query depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkspaceKey {
    /// The routine's name (`"potrf"`, …), informational and distinguishing.
    pub routine: &'static str,
    /// `size_of::<T>()` of the call's scalar.
    pub dtype_size: usize,
    /// The matrix dimension the query was made for.
    pub n: i64,
    /// The triangle of the query (`true`: lower); the lower and upper
    /// paths of a routine may need different workspaces.
    pub lower: bool,
    /// [`MathMode::discriminant`](super::MathMode::discriminant).
    pub math_mode: u32,
}

/// Every buffer-size query made on this handle, keyed by its inputs.
#[derive(Debug, Default)]
pub struct WorkspaceCache {
    sizes: Mutex<HashMap<WorkspaceKey, usize>>,
}

impl WorkspaceCache {
    /// The cached size, if this exact query was made before.
    pub fn size(&self, key: &WorkspaceKey) -> Option<usize> {
        self.sizes.lock().unwrap_or_else(|e| e.into_inner()).get(key).copied()
    }

    /// Cache a query result.
    pub fn insert(&self, key: WorkspaceKey, bytes: usize) {
        self.sizes.lock().unwrap_or_else(|e| e.into_inner()).insert(key, bytes);
    }
}
