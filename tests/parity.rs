//! Compares tenuis with Python's ONNX Runtime: the same model and inputs must give
//! the same outputs.
//!
//! Run with `--nocapture` to see the measured error.

mod common;

use common::{
    E5, MINILM, MOBILENET, Text, embed, env_path, integers, load_reference, load_texts, model_path,
};
use tenuis::{Runtime, Session, Tensor};

fn load(model: &str) -> Session {
    let runtime = Runtime::load(env_path("TENUIS_ORT_LIB")).unwrap();
    println!("{runtime:?}");
    Session::builder(&runtime).load(model_path(model)).unwrap()
}

/// The check numpy's `assert_allclose` makes with `atol=1e-5` and its default `rtol`.
fn is_close(actual: f32, expected: f32) -> bool {
    let (actual, expected) = (f64::from(actual), f64::from(expected));
    (actual - expected).abs() <= 1e-5 + 1e-7 * expected.abs()
}

fn assert_close(text: &Text, actual: &[f32]) {
    assert_eq!(actual.len(), text.vector.len(), "{}", text.text);
    for (i, (&a, &e)) in actual.iter().zip(&text.vector).enumerate() {
        assert!(
            is_close(a, e),
            "{}, dimension {i}: {a} but expected {e}",
            text.text
        );
    }
}

/// Prints the largest difference, then checks every value.
fn assert_all_close(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    let pairs = || actual.iter().zip(expected);
    let max_error = pairs().map(|(a, e)| (a - e).abs()).fold(0f32, f32::max);
    println!("tenuis: {name}: maximum absolute error {max_error:e}");
    for (i, (&a, &e)) in pairs().enumerate() {
        assert!(is_close(a, e), "{name}, value {i}: {a} but expected {e}");
    }
}

#[test]
fn reference_is_usable() {
    for text in load_texts() {
        assert!((1..=256).contains(&text.tokens.len()), "{}", text.text);
        let length = text.vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 1e-5, "{}: {length}", text.text);
    }
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn e5_vectors_match() {
    let session = load(E5);
    let texts = load_texts();
    let actual: Vec<f32> = texts
        .iter()
        .flat_map(|t| embed(&session, &t.tokens))
        .collect();
    let expected: Vec<f32> = texts.iter().flat_map(|t| t.vector.clone()).collect();
    assert_all_close("e5", &actual, &expected);
}

/// Scores for query and passage pairs of different lengths, in one padded batch.
#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn minilm_scores_match() {
    let (inputs, expected) = load_reference("minilm", MINILM);
    let input = |name: &str| {
        let rows = inputs[name].as_array().unwrap();
        let data: Vec<i64> = rows.iter().flat_map(integers).collect();
        Tensor::from_i64(&[rows.len(), data.len() / rows.len()], data).unwrap()
    };
    let outputs = load(MINILM)
        .run(&[
            ("input_ids", &input("input_ids")),
            ("attention_mask", &input("attention_mask")),
            ("token_type_ids", &input("token_type_ids")),
        ])
        .unwrap();
    assert_eq!(outputs[0].shape(), [expected.len(), 1]);
    assert_all_close("minilm", outputs[0].as_f32().unwrap(), &expected);
}

/// Class scores for a batch of images, made as scripts/reference.py makes them.
#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn mobilenet_scores_match() {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let (inputs, expected) = load_reference("mobilenet", MOBILENET);
    let images = inputs["images"].as_u64().unwrap() as usize;
    let shape = [images, 3, 224, 224];
    let mut data = Vec::with_capacity(shape.iter().product());
    for image in 0..images {
        for channel in 0..3 {
            for y in 0..224 {
                for x in 0..224 {
                    let pixel = ((image + 1) * x + 2 * (channel + 1) * y + 60 * channel) % 256;
                    data.push((pixel as f32 / 255.0 - MEAN[channel]) / STD[channel]);
                }
            }
        }
    }
    let input = Tensor::from_f32(&shape, data).unwrap();
    let outputs = load(MOBILENET).run(&[("input", &input)]).unwrap();
    assert_eq!(outputs[0].shape(), [images, 1000]);
    assert_all_close("mobilenet", outputs[0].as_f32().unwrap(), &expected);
}

/// The evidence for `Session` being `Sync`, with THREAD-SAFETY.md.
#[test]
#[ignore = "needs TENUIS_ORT_LIB and TENUIS_MODELS"]
fn concurrent_runs_match() {
    let session = load(E5);
    let texts = load_texts();
    std::thread::scope(|s| {
        for thread in 0..8 {
            let (session, texts) = (&session, &texts);
            s.spawn(move || {
                // Each thread starts elsewhere, so different inputs run at the same time.
                let start = thread * texts.len() / 8;
                for text in texts.iter().cycle().skip(start).take(texts.len() * 3) {
                    assert_close(text, &embed(session, &text.tokens));
                }
            });
        }
    });
}
