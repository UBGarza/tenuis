//! In its own process, because it changes the process environment.
#![cfg(unix)]

mod common;

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn telemetry_is_disabled_before_the_runtime_loads() {
    // SAFETY: this process has one test, and nothing else reads the environment now.
    unsafe { std::env::remove_var("ORT_DISABLE_TELEMETRY") };
    let _runtime = tenuis::Runtime::load(common::env_path("TENUIS_ORT_LIB")).unwrap();
    assert_eq!(std::env::var("ORT_DISABLE_TELEMETRY").unwrap(), "1");
}
