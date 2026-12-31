//! In its own process, because a process keeps the first runtime path it loads.

mod common;

use common::env_path;
use std::path::Path;
use tenuis::{Error, Runtime};

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_OLD_ORT_LIB"]
fn first_successful_load_fixes_the_path() {
    let original = env_path("TENUIS_ORT_LIB");
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tenuis tëst ランタイム");
    std::fs::create_dir_all(&folder).unwrap();
    // No extension, which Windows would otherwise complete with `.dll`.
    let copy = folder.join("ort");
    std::fs::copy(&original, &copy).unwrap();

    // A refused library doesn't count.
    let e = Runtime::load(env_path("TENUIS_OLD_ORT_LIB")).unwrap_err();
    assert!(matches!(e, Error::RuntimeTooOld { .. }), "{e}");

    let runtime = Runtime::load(&copy).unwrap();
    assert_eq!(runtime.version(), "1.32.0");

    let e = Runtime::load(&original).unwrap_err();
    assert!(matches!(e, Error::RuntimeAlreadyLoaded { .. }), "{e}");
    for path in [&copy, &original] {
        assert!(e.to_string().contains(&path.display().to_string()), "{e}");
    }
    drop(runtime);
    let e = Runtime::load(&original).unwrap_err();
    assert!(matches!(e, Error::RuntimeAlreadyLoaded { .. }), "{e}");
}
