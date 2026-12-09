//! The path-parity test of skill `driver-translation-parity` §9: every builder
//! and translation of the CPU tree has a same-named file in this crate, or is
//! listed below with its reason; likewise every CPU linalg entry has its
//! `func_impl/` twin, or a row in [`ENTRY_UNIMPLEMENTED`]. Adding a CPU
//! routine or entry without a device twin (or a reasoned entry) fails here,
//! not in a reader's memory.
//!
//! The device file name says which cuSOLVER API the file calls:
//! `<routine>.rs` calls the legacy typed entries, `x<routine>.rs` the generic
//! `cusolverDnX<routine>` ones. A routine whose generic entry is version-gated
//! carries both, and the file named after the CPU routine (the one with the
//! seam impl) dispatches.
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

/// Device translations with no CPU source, and the reason (the reverse check's
/// escape hatch: a device-only tier is a declared deviation, not an orphan).
const DEVICE_ONLY: &[(&str, &str)] = &[
    (
        "src/driver_impl/cusolver/solve/xhetrf.rs",
        "the CPU tree translates no `?hetrf`: the Hermitian indefinite form reaches it only through \
         `?sysv`'s internal choice, and the generic entry serves the complex Hermitian form the \
         legacy symmetric `?sytrf` cannot",
    ),
    (
        "src/driver_impl/cusolver/solve/xhetrs.rs",
        "the CPU tree translates no `?hetrs`, and no CPU routine takes the generic entry's 64-bit \
         pivots; the composition that uses it is `solve/sysv.rs`",
    ),
    (
        "src/driver_impl/cusolver/solve/xsytrs.rs",
        "the generic Xsytrs solve has no CPU twin: `?sytrs` is not a builder on either tree, and its \
         pivots are the generic entry's i64, so the composition lives in `solve/sysv.rs`",
    ),
];

/// The CPU linalg entries (`rstsr-linalg-traits/src/blas_impl/<name>.rs`) and
/// their device twins (`src/linalg/func_impl/<name>.rs`): one file per entry,
/// or a row here with the reason.
const ENTRY_UNIMPLEMENTED: &[(&str, &str)] = &[
    ("coshm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("cosm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("det.rs", "not yet translated: the twin lands with its routine's translation"),
    ("eig.rs", "deferred: the general eigensolver is not translated"),
    ("eigvals.rs", "deferred: the general eigensolver is not translated"),
    ("expm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("fractional_matrix_power.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("funm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("inv.rs", "not yet translated: the twin lands with its routine's translation"),
    ("ldl.rs", "not yet translated: the twin lands with its routine's translation"),
    ("logm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("lstsq.rs", "declared absent: no SVD-based least-squares driver on the device"),
    ("lu.rs", "not yet translated: the twin lands with its routine's translation"),
    ("lu_factor.rs", "not yet translated: the twin lands with its routine's translation"),
    ("lu_solve.rs", "not yet translated: the twin lands with its routine's translation"),
    ("matrix_power.rs", "not yet translated: the twin lands with its routine's translation"),
    ("matrix_rank.rs", "not yet translated: the twin lands with its routine's translation"),
    ("norm.rs", "not yet translated: the twin lands with its routine's translation"),
    ("pinv.rs", "not yet translated: the twin lands with its routine's translation"),
    ("qr.rs", "not yet translated: the twin lands with its routine's translation"),
    ("schur.rs", "declared absent: no Schur decomposition on the device"),
    ("sinhm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("sinm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("slogdet.rs", "not yet translated: the twin lands with its routine's translation"),
    ("solve_general.rs", "not yet translated: the twin lands with its routine's translation"),
    ("solve_symmetric.rs", "not yet translated: the twin lands with its routine's translation"),
    ("sqrtm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("svd.rs", "not yet translated: the twin lands with its routine's translation"),
    ("svdvals.rs", "not yet translated: the twin lands with its routine's translation"),
    ("tanhm.rs", "declared absent: a matrix function, not in the device linalg surface"),
    ("tanm.rs", "declared absent: a matrix function, not in the device linalg surface"),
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

/// `src/a/b/potrf.rs` -> `src/a/b/xpotrf.rs`: the file that calls the generic
/// entry for the same routine.
fn with_route_prefix(relative: &str) -> String {
    match relative.rsplit_once('/') {
        Some((dir, file)) => format!("{dir}/x{file}"),
        None => format!("x{relative}"),
    }
}

/// The inverse, when the stem carries the prefix.
fn without_route_prefix(relative: &str) -> Option<String> {
    let (dir, file) = relative.rsplit_once('/')?;
    let stripped = file.strip_prefix('x')?;
    Some(format!("{dir}/{stripped}"))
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
        let has_twin = manifest(&device).is_file() || manifest(&with_route_prefix(&device)).is_file();
        let unimplemented = UNIMPLEMENTED.iter().find(|(k, _)| k == key);
        let elsewhere = EXPRESSED_ELSEWHERE.iter().find(|(k, _)| k == key);
        if has_twin {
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
        let declared = DEVICE_ONLY.iter().find(|(k, _)| k == key);
        if declared.is_some() {
            continue;
        }
        if let Some(source) = cpu_path(key) {
            let stripped = without_route_prefix(&source);
            let sourced =
                cpu.join(&source).is_file() || stripped.as_ref().is_some_and(|stripped| cpu.join(stripped).is_file());
            assert!(sourced, "{key}: orphan device translation, no CPU source at {source}");
        }
    }
    for (key, reason) in DEVICE_ONLY {
        assert!(!reason.is_empty(), "{key}: declared device-only without a reason");
        assert!(manifest(key).is_file(), "{key}: declared device-only, but the file does not exist");
        if let Some(source) = cpu_path(key) {
            let stripped = without_route_prefix(&source);
            let sourced =
                cpu.join(&source).is_file() || stripped.as_ref().is_some_and(|stripped| cpu.join(stripped).is_file());
            assert!(!sourced, "{key}: declared device-only, but a CPU source exists at {source}");
        }
    }
}

#[test]
fn no_declaration_is_listed_twice() {
    fn check(name: &str, list: &[(&str, &str)]) {
        for (i, (key, reason)) in list.iter().enumerate() {
            assert!(!reason.is_empty(), "{key}: declared in {name} without a reason");
            assert!(!list[..i].iter().any(|(k, _)| k == key), "{key}: declared twice in {name}");
        }
    }
    check("UNIMPLEMENTED", UNIMPLEMENTED);
    check("EXPRESSED_ELSEWHERE", EXPRESSED_ELSEWHERE);
    check("DEVICE_ONLY", DEVICE_ONLY);
    check("ENTRY_UNIMPLEMENTED", ENTRY_UNIMPLEMENTED);
    for (key, _) in UNIMPLEMENTED {
        assert!(
            !EXPRESSED_ELSEWHERE.iter().any(|(k, _)| k == key),
            "{key}: declared both unimplemented and expressed elsewhere"
        );
    }
}

#[test]
fn every_cpu_linalg_entry_has_a_device_twin() {
    let cpu = manifest("../../rstsr-linalg-traits/src/blas_impl");
    assert!(cpu.is_dir(), "the CPU entries are not at {}: run from the workspace", cpu.display());
    let mut names = Vec::new();
    for entry in std::fs::read_dir(&cpu).unwrap_or_else(|_| panic!("cannot read {}", cpu.display())) {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if name.ends_with(".rs") {
            names.push(name);
        }
    }
    names.sort();

    for name in &names {
        let twin = manifest(&format!("src/linalg/func_impl/{name}"));
        let declared = ENTRY_UNIMPLEMENTED.iter().find(|(key, _)| key == name);
        if twin.is_file() {
            assert!(declared.is_none(), "{name}: has a device twin, but is listed unimplemented");
        } else if let Some((_, reason)) = declared {
            assert!(!reason.is_empty(), "{name}: unimplemented without a reason");
        } else {
            panic!("{name}: no device twin and no declaration; add the entry twin or list it with the reason");
        }
    }

    for entry in std::fs::read_dir(manifest("src/linalg/func_impl")).expect("cannot read func_impl") {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if name.ends_with(".rs") && name != "mod.rs" {
            assert!(cpu.join(&name).is_file(), "{name}: orphan device entry, no CPU source");
        }
    }
}
