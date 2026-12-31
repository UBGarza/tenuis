mod common;

use common::{E5, env_path, model_path};
use std::path::Path;
use tenuis::{DataType, Device, Error, Runtime, Session, Tensor};

const TOKENS: [i64; 7] = [0, 41, 1294, 12, 80583, 214, 2];

fn runtime() -> Runtime {
    Runtime::load(env_path("TENUIS_ORT_LIB")).unwrap()
}

fn e5() -> Session {
    Session::builder(&runtime())
        .device(Device::Cpu)
        .load(model_path(E5))
        .unwrap()
}

/// The E5 model's inputs: the ids, an attention mask of ones and zero token type ids.
fn e5_inputs(shape: [usize; 2], ids: Vec<i64>) -> [(&'static str, Tensor); 3] {
    let n = ids.len();
    [
        ("input_ids", Tensor::from_i64(&shape, ids).unwrap()),
        (
            "attention_mask",
            Tensor::from_i64(&shape, vec![1; n]).unwrap(),
        ),
        (
            "token_type_ids",
            Tensor::from_i64(&shape, vec![0; n]).unwrap(),
        ),
    ]
}

fn run(session: &Session, inputs: &[(&str, Tensor)]) -> Result<Vec<Tensor>, Error> {
    let inputs: Vec<_> = inputs.iter().map(|(name, t)| (*name, t)).collect();
    session.run(&inputs)
}

#[test]
fn runtime_and_session_are_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<Runtime>();
    check::<Session>();
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn reports_inputs_and_outputs() {
    let session = e5();
    let names: Vec<_> = session.inputs().iter().map(|i| i.name()).collect();
    assert_eq!(names, ["input_ids", "attention_mask", "token_type_ids"]);
    for input in session.inputs() {
        assert_eq!(input.data_type(), DataType::I64);
        assert_eq!(input.shape(), [None, None]);
    }
    let [output] = session.outputs() else {
        panic!("{:?}", session.outputs())
    };
    assert_eq!(output.name(), "last_hidden_state");
    assert_eq!(output.data_type(), DataType::F32);
    assert_eq!(output.shape(), [None, None, Some(384)]);
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn repeated_runs_give_the_same_output() {
    let session = e5();
    let inputs = e5_inputs([1, 7], TOKENS.to_vec());
    let first = run(&session, &inputs).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].shape(), [1, 7, 384]);
    let values = first[0].as_f32().unwrap();
    assert!(values.iter().all(|v| v.is_finite()));
    assert!(values.iter().any(|&v| v != 0.0));
    for _ in 0..50 {
        assert_eq!(run(&session, &inputs).unwrap(), first);
    }
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn batch_size_can_change_between_runs() {
    // Values aren't compared with batch size 1: this quantized model scales its numbers
    // per batch, so they differ.
    let session = e5();
    for batch in [1, 2, 3] {
        let inputs = e5_inputs([batch, 7], TOKENS.repeat(batch));
        let outputs = run(&session, &inputs).unwrap();
        assert_eq!(outputs[0].shape(), [batch, 7, 384]);
    }
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn bad_inputs_are_errors_and_leave_the_session_usable() {
    let session = e5();
    let good = e5_inputs([1, 7], TOKENS.to_vec());

    let mut wrong_type = good.clone();
    wrong_type[0].1 = Tensor::from_f32(&[1, 7], vec![0.0; 7]).unwrap();
    let mut unknown_name = good.clone();
    unknown_name[0].0 = "no_such_input";
    for bad in [&good[..1], &[], &wrong_type, &unknown_name] {
        match run(&session, bad) {
            Err(Error::Ort { message, .. }) => assert!(!message.is_empty()),
            other => panic!("{other:?}"),
        }
    }

    let mut nul_name = good.clone();
    nul_name[0].0 = "input\0ids";
    let e = run(&session, &nul_name).unwrap_err();
    assert!(matches!(e, Error::InvalidInput { .. }), "{e}");

    assert!(run(&session, &good).is_ok());
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn zero_length_sequence_does_not_crash() {
    let session = e5();
    match run(&session, &e5_inputs([1, 0], vec![])) {
        Ok(outputs) => assert_eq!(outputs[0].as_f32().unwrap().len(), 0),
        Err(e) => assert!(matches!(e, Error::Ort { .. }), "{e}"),
    }
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn invalid_and_missing_models_are_errors() {
    let runtime = runtime();
    for file in ["Cargo.toml", "no-such-model.onnx"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        let e = Session::builder(&runtime).load(path).unwrap_err();
        assert!(matches!(e, Error::Ort { .. }), "{e}");
    }
    let e = Session::builder(&runtime).load("a\0b.onnx").unwrap_err();
    assert!(matches!(e, Error::InvalidInput { .. }), "{e}");
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn model_path_can_have_spaces_and_non_ascii_characters() {
    let model = model_path(E5);
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("mödel テスト");
    std::fs::create_dir_all(&folder).unwrap();
    let link = folder.join("modèle 1.onnx");
    if !link.exists() && std::fs::hard_link(&model, &link).is_err() {
        std::fs::copy(&model, &link).unwrap();
    }
    Session::builder(&runtime()).load(&link).unwrap();
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn session_outlives_the_runtime_handle() {
    let runtime = runtime();
    let session = Session::builder(&runtime)
        .intra_op_threads(1)
        .load(model_path(E5))
        .unwrap();
    drop(runtime);
    assert!(run(&session, &e5_inputs([1, 7], TOKENS.to_vec())).is_ok());
}
