//! Checks that tenuis frees what it uses: the same work, repeated, must not keep taking more
//! memory. scripts/linux/check-memory.sh runs this under Valgrind too, which also finds small
//! leaks and invalid memory access.
//!
//! Linux only, because it reads the process's memory use from /proc. The code it checks is
//! the same on every system. In its own file, so that no other test runs in the process.
#![cfg(target_os = "linux")]

mod common;

use common::env_path;
use std::path::Path;
use tenuis::{Error, F16, Runtime, Session, Tensor};

/// Everything that takes native memory, including the ways it can fail.
fn work(elements: usize) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let runtime = Runtime::load(env_path("TENUIS_ORT_LIB")).unwrap();
    let load = |file: &str| {
        Session::builder(&runtime)
            .intra_op_threads(1)
            .load(folder.join(file))
    };

    let not_a_model = load("README.md").unwrap_err();
    assert!(matches!(not_a_model, Error::Ort { .. }), "{not_a_model}");
    let unsupported = load("unsupported.onnx").unwrap_err();
    assert!(
        matches!(unsupported, Error::Unsupported { .. }),
        "{unsupported}"
    );

    let session = load("types.onnx").unwrap();
    let shape = [elements];
    let f16 = Tensor::from_f16(&shape, vec![F16::from_bits(0x3C00); elements]).unwrap();
    let f32 = Tensor::from_f32(&shape, vec![1.0; elements]).unwrap();
    let i32 = Tensor::from_i32(&shape, vec![1; elements]).unwrap();
    let i64 = Tensor::from_i64(&shape, vec![1; elements]).unwrap();
    let good = [("f16", &f16), ("f32", &f32), ("i32", &i32), ("i64", &i64)];
    for _ in 0..3 {
        let outputs = session.run(&good).unwrap();
        assert_eq!(outputs[0].as_f32().unwrap(), f32.as_f32().unwrap());
    }

    let mut wrong_type = good;
    wrong_type[0].1 = &f32;
    let mut unknown_name = good;
    unknown_name[3].0 = "no_such_input";
    let mut nul_in_name = good;
    nul_in_name[3].0 = "i\0";
    for bad in [&good[..3], &wrong_type, &unknown_name, &nul_in_name] {
        assert!(session.run(bad).is_err());
    }
}

/// The process's resident memory in KiB.
fn memory_used() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmRSS:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn memory_use_stays_level() {
    if std::env::var_os("TENUIS_VALGRIND").is_some() {
        // Valgrind finds leaks itself, and holds on to freed memory, so growth means nothing.
        for _ in 0..4 {
            work(1000);
        }
        return;
    }
    // Large tensors, so that a leaked one shows; then small ones and many repeats, for the
    // small objects around them.
    for (elements, repeats) in [(100_000, 200), (4, 500)] {
        for _ in 0..repeats / 4 {
            work(elements);
        }
        let before = memory_used();
        for _ in 0..repeats {
            work(elements);
        }
        let growth = memory_used().saturating_sub(before);
        println!("tenuis: {repeats} repeats, {elements} elements: memory grew by {growth} KiB");
        // Normal variation reached 3.7 MiB on a hosted runner. Leaking the smallest large tensor
        // each time would add about 40 MiB.
        assert!(growth < 16 * 1024, "memory grew by {growth} KiB");
    }
}
