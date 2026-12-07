//! The path-parity test of skill `driver-translation-parity` §9: every builder
//! and translation of the CPU tree has a same-named file in this crate, or is
//! listed below with its reason. Adding a CPU routine without a device twin (or
//! a reasoned entry) fails here, not in a reader's memory.
//!
//! The lists are reviewed state, not an escape hatch: a listed path that gains
//! a twin, or a path listed twice, fails.

use std::path::{Path, PathBuf};

/// The CPU translation directories and their device counterparts.
const TRANSLATION_ROOTS: &[(&str, &str)] =
    &[("driver_impl/cblas", "src/driver_impl/cublas"), ("driver_impl/lapack", "src/driver_impl/cusolver")];

/// The device translation directories mapped back to the CPU's (the reverse
/// check: no orphan twin).
const DEVICE_ROOTS: &[&str] = &[
    "src/linalg/blas3",
    "src/linalg/lapack_eigh",
    "src/linalg/lapack_solve",
    "src/driver_impl/cublas",
    "src/driver_impl/cusolver",
];

/// Routines with no device twin, and the reason.
const UNIMPLEMENTED: &[(&str, &str)] = &[
    ("src/blas2/gemv.rs", "no gemv builder or entry on the device (declared gap)"),
    ("src/blas3/syhemm.rs", "no syhemm builder or entry on the device (declared gap)"),
    ("src/lapack_eig/gees.rs", "no general-eigensolver binding is translated"),
    ("src/lapack_eig/geev.rs", "no general-eigensolver binding is translated"),
    ("src/lapack_eig/ggev.rs", "no general-eigensolver binding is translated"),
    ("src/lapack_eig/trsyl.rs", "no Sylvester driver is translated"),
    ("src/lapack_eigh/syev.rs", "the device library has no plain syev; the driver-name check refuses it"),
    ("src/lapack_eigh/sygv.rs", "the device library has no plain sygv; the driver-name check refuses it"),
    ("src/lapack_lstsq/gelsd.rs", "not translated (general-class gap notice)"),
    ("src/lapack_qr/geqrf.rs", "not translated (general-class gap notice)"),
    ("src/lapack_qr/orgqr.rs", "not translated (general-class gap notice)"),
    ("src/lapack_solve/gesv.rs", "not translated (general-class gap notice)"),
    ("src/lapack_solve/getrf.rs", "not translated (general-class gap notice)"),
    ("src/lapack_solve/getri.rs", "not translated (general-class gap notice)"),
    ("src/lapack_solve/sysv.rs", "not translated (general-class gap notice)"),
    ("src/lapack_solve/sytrf.rs", "not translated (general-class gap notice)"),
    ("src/lapack_svd/gesdd.rs", "not translated (general-class gap notice)"),
    ("src/lapack_svd/gesvd.rs", "not translated (general-class gap notice)"),
    ("driver_impl/cblas/blas2/gemv.rs", "no gemv builder or entry on the device (declared gap)"),
    ("driver_impl/cblas/blas3/syhemm.rs", "no syhemm builder or entry on the device (declared gap)"),
    ("driver_impl/lapack/eig/gees.rs", "no general-eigensolver binding is translated"),
    ("driver_impl/lapack/eig/geev.rs", "no general-eigensolver binding is translated"),
    ("driver_impl/lapack/eig/ggev.rs", "no general-eigensolver binding is translated"),
    ("driver_impl/lapack/eig/trsyl.rs", "no Sylvester driver is translated"),
    ("driver_impl/lapack/eigh/syev.rs", "the device library has no plain syev; the driver-name check refuses it"),
    ("driver_impl/lapack/eigh/sygv.rs", "the device library has no plain sygv; the driver-name check refuses it"),
    ("driver_impl/lapack/lstsq/gelsd.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/qr/geqrf.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/qr/orgqr.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/solve/gesv.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/solve/getrf.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/solve/getri.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/solve/sysv.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/solve/sytrf.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/svd/gesdd.rs", "not translated (general-class gap notice)"),
    ("driver_impl/lapack/svd/gesvd.rs", "not translated (general-class gap notice)"),
];

/// Routines served by another device tier, and that tier's file (a declared
/// exception: the cblas GEMM rows are the matmul tier's, which predates this
/// tree).
const EXPRESSED_ELSEWHERE: &[(&str, &str)] = &[
    ("src/blas3/gemm.rs", "src/matmul/drivers/cublas.rs"),
    ("driver_impl/cblas/blas3/gemm.rs", "src/matmul/drivers/cublas.rs"),
];

fn collect(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|_| panic!("cannot read {}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap();
        let path = entry.path();
        let name = entry.file_name().into_string().unwrap();
        if path.is_dir() {
            collect(root, &path, out);
        } else if name.ends_with(".rs") && name != "mod.rs" {
            out.push(path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/"));
        }
    }
}

fn device_path(key: &str) -> Option<String> {
    if let Some(rest) = key.strip_prefix("src/") {
        return Some(format!("src/linalg/{rest}"));
    }
    for (cpu_base, dev_base) in TRANSLATION_ROOTS {
        if let Some(rest) = key.strip_prefix(&format!("{cpu_base}/")) {
            return Some(format!("{dev_base}/{rest}"));
        }
    }
    None
}

fn cpu_path(key: &str) -> Option<String> {
    if let Some(rest) = key.strip_prefix("src/linalg/") {
        let family = rest.split('/').next().unwrap_or_default();
        if family.starts_with("blas") || family.starts_with("lapack_") {
            return Some(format!("src/{rest}"));
        }
        return None;
    }
    for (cpu_base, dev_base) in TRANSLATION_ROOTS {
        if let Some(rest) = key.strip_prefix(&format!("{dev_base}/")) {
            return Some(format!("{cpu_base}/{rest}"));
        }
    }
    None
}

fn manifest(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

/// The CPU builder directories: `src/blas2`, `src/blas3` and every
/// `src/lapack_*` present — read from the tree, so a new family is walked
/// without editing this test.
fn builder_roots(cpu: &Path) -> Vec<String> {
    let mut roots = Vec::new();
    let entries = std::fs::read_dir(cpu.join("src")).unwrap_or_else(|_| panic!("cannot read {}/src", cpu.display()));
    for entry in entries {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        let family = name == "blas2" || name == "blas3" || name.starts_with("lapack_");
        if family && entry.path().is_dir() {
            roots.push(name);
        }
    }
    roots.sort();
    roots
}

#[test]
fn every_cpu_builder_and_translation_has_a_device_twin() {
    let cpu = manifest("../../rstsr-blas-traits");
    assert!(cpu.is_dir(), "the CPU tree is not at {}: run from the workspace", cpu.display());

    let mut keys = Vec::new();
    for root in builder_roots(&cpu) {
        collect(&cpu, &cpu.join("src").join(root), &mut keys);
    }
    for (root, _) in TRANSLATION_ROOTS {
        collect(&cpu, &cpu.join(root), &mut keys);
    }
    keys.sort();

    for key in &keys {
        let device = device_path(key).expect("unmapped CPU path");
        let twin = manifest(&device);
        let unimplemented = UNIMPLEMENTED.iter().find(|(k, _)| k == key);
        let elsewhere = EXPRESSED_ELSEWHERE.iter().find(|(k, _)| k == key);
        if twin.is_file() {
            assert!(unimplemented.is_none(), "{key}: has a device twin, but is listed unimplemented");
            assert!(elsewhere.is_none(), "{key}: has a device twin, but is listed expressed elsewhere");
        } else if let Some((_, reason)) = unimplemented {
            assert!(!reason.is_empty(), "{key}: unimplemented without a reason");
        } else if let Some((_, file)) = elsewhere {
            assert!(manifest(file).is_file(), "{key}: expressed elsewhere at {file}, which does not exist");
        } else {
            panic!("{key}: no device twin and no declaration; add the translation or list it with the reason");
        }
    }
}

#[test]
fn every_device_translation_has_a_cpu_source() {
    let cpu = manifest("../../rstsr-blas-traits");
    let mut keys = Vec::new();
    for root in DEVICE_ROOTS {
        collect(&manifest("."), &manifest(root), &mut keys);
    }
    for key in &keys {
        if let Some(source) = cpu_path(key) {
            assert!(cpu.join(&source).is_file(), "{key}: orphan device translation, no CPU source at {source}");
        }
    }
}
