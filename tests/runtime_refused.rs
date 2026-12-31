//! Libraries that must be refused. No test here may load a runtime successfully: that fixes
//! the process's runtime path, and the others would then fail for that reason instead.

mod common;

use common::env_path;
use std::path::Path;
use tenuis::{Error, Runtime};

#[test]
fn bare_name_and_relative_path_are_refused() {
    for path in ["onnxruntime.dll", "./lib/onnxruntime.dll"] {
        let e = Runtime::load(path).unwrap_err();
        assert!(matches!(e, Error::RuntimePathNotAbsolute { .. }), "{e}");
    }
}

#[test]
fn missing_file_is_a_load_error() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("no-such-runtime.dll");
    let e = Runtime::load(&path).unwrap_err();
    assert!(matches!(e, Error::RuntimeLoad { .. }), "{e}");
    assert!(e.to_string().contains("no-such-runtime.dll"), "{e}");
}

#[test]
fn file_that_is_not_a_library_is_a_load_error() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let e = Runtime::load(path).unwrap_err();
    assert!(matches!(e, Error::RuntimeLoad { .. }), "{e}");
}

#[test]
fn library_that_is_not_onnx_runtime_is_a_load_error() {
    let path = if cfg!(windows) {
        r"C:\Windows\System32\version.dll"
    } else if cfg!(target_os = "macos") {
        return; // system libraries aren't files on disk there
    } else {
        "/lib/x86_64-linux-gnu/libm.so.6"
    };
    let e = Runtime::load(path).unwrap_err();
    assert!(matches!(e, Error::RuntimeLoad { .. }), "{e}");
}

#[test]
#[ignore = "needs TENUIS_OLD_ORT_LIB"]
fn old_runtime_is_refused_with_its_version_and_path() {
    let old = env_path("TENUIS_OLD_ORT_LIB");
    let e = Runtime::load(&old).unwrap_err();
    assert!(
        matches!(&e, Error::RuntimeTooOld { found, .. } if found.starts_with("1.17")),
        "{e}"
    );
    assert!(e.to_string().contains(&old.display().to_string()), "{e}");
}

/// Windows adds `.dll` to a library name without an extension, which would load a file other
/// than the one that was checked.
#[test]
#[cfg(windows)]
#[ignore = "needs TENUIS_ORT_LIB"]
fn a_dll_next_to_the_requested_file_is_not_loaded_instead() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("no extension");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::copy(env_path("TENUIS_ORT_LIB"), folder.join("ort.dll")).unwrap();
    let requested = folder.join("ort");
    std::fs::write(&requested, "not a library").unwrap();
    let e = Runtime::load(requested).unwrap_err();
    assert!(matches!(e, Error::RuntimeLoad { .. }), "{e}");
}
