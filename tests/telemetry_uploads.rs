//! The program that `scripts/linux/check-telemetry.sh` watches. On its own it only shows that
//! a session loads.
#![cfg(unix)]

mod common;

use common::{E5, env_path, model_path};
use tenuis::{Runtime, Session};

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn keeps_a_session_open() {
    let runtime = Runtime::load(env_path("TENUIS_ORT_LIB")).unwrap();
    let _session = Session::builder(&runtime).load(model_path(E5)).unwrap();
    // ONNX Runtime first tries to upload some seconds after it starts.
    let seconds = std::env::var("TENUIS_KEEP_OPEN_SECONDS").map_or(0, |s| s.parse().unwrap());
    std::thread::sleep(std::time::Duration::from_secs(seconds));
}
