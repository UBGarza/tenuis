//! Uses sessions from several threads. scripts/linux/check-threads.sh runs these under
//! Helgrind, which looks for threads that use the same memory without coordinating.
//!
//! Each run uses one thread, because Helgrind can't follow ONNX Runtime's own thread pool. It
//! can't follow Rust's locks, channels and scopes either, so these tests wait with `join`.
//! `concurrent_runs_match` in parity.rs shares a session with the thread pool in use.

mod common;

use common::{MINILM, MOBILENET, env_path, integers, load_reference, model_path};
use std::path::Path;
use tenuis::{F16, Runtime, Session, Tensor};

type Inputs = Vec<(&'static str, Tensor)>;

fn load(model: &Path) -> Session {
    let runtime = Runtime::load(env_path("TENUIS_ORT_LIB")).unwrap();
    let builder = Session::builder(&runtime).intra_op_threads(1);
    builder.load(model).unwrap()
}

/// A model with every data type, and inputs for it.
fn types() -> (Session, Inputs) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let f16 = Tensor::from_f16(&[4], vec![F16::from_bits(0x3E00); 4]).unwrap();
    let inputs = vec![
        ("f16", f16),
        ("f32", Tensor::from_f32(&[4], vec![1.5; 4]).unwrap()),
        ("i32", Tensor::from_i32(&[4], vec![2; 4]).unwrap()),
        ("i64", Tensor::from_i64(&[4], vec![3; 4]).unwrap()),
    ];
    (load(&folder.join("types.onnx")), inputs)
}

fn run(session: &Session, inputs: &Inputs) -> Vec<f32> {
    let inputs: Vec<_> = inputs.iter().map(|(name, t)| (*name, t)).collect();
    session.run(&inputs).unwrap()[0].as_f32().unwrap().to_vec()
}

/// Four threads run one session, and must all get what a single thread gets.
fn share((session, inputs): (Session, Inputs), repeats: usize) {
    let expected = run(&session, &inputs);
    let check = || (0..repeats).for_each(|_| assert_eq!(run(&session, &inputs), expected));
    std::thread::scope(|s| {
        let threads = [(); 4].map(|()| s.spawn(check));
        threads
            .into_iter()
            .for_each(|thread| thread.join().unwrap());
    });
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn share_types() {
    share(types(), 20);
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn share_minilm() {
    let (saved, _) = load_reference("minilm", MINILM);
    let input = |name| {
        let row = integers(&saved[name][0]);
        (name, Tensor::from_i64(&[1, row.len()], row).unwrap())
    };
    let inputs = ["input_ids", "attention_mask", "token_type_ids"].map(input);
    share((load(&model_path(MINILM)), inputs.into()), 3);
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn share_mobilenet() {
    let pixels = (0..3 * 224 * 224).map(|i| (i % 251) as f32 / 251.0);
    let image = Tensor::from_f32(&[1, 3, 224, 224], pixels.collect()).unwrap();
    share((load(&model_path(MOBILENET)), vec![("input", image)]), 3);
}

/// One thread loads the runtime and a model, another runs it, and a third drops it.
#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn move_between_threads() {
    let (session, inputs) = std::thread::spawn(types).join().unwrap();
    let session = std::thread::spawn(move || {
        run(&session, &inputs);
        session
    });
    let session = session.join().unwrap();
    std::thread::spawn(move || drop(session)).join().unwrap();
}
