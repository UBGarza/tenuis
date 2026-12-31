mod common;

use common::env_path;
use tenuis::Runtime;

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn loads_again_while_in_use_and_after_drop() {
    let path = env_path("TENUIS_ORT_LIB");
    for _ in 0..20 {
        let a = Runtime::load(&path).unwrap();
        let b = Runtime::load(&path).unwrap();
        assert_eq!(a.path(), b.path());
    }
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn loads_from_many_threads_at_once() {
    let path = env_path("TENUIS_ORT_LIB");
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..20 {
                    assert_eq!(Runtime::load(&path).unwrap().version(), "1.32.0");
                }
            });
        }
    });
}
