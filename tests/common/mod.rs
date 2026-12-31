#![allow(dead_code)] // each test file uses only part of this

use serde_json::Value;
use std::path::{Path, PathBuf};
use tenuis::{Session, Tensor};

/// Length of the E5 model's vectors.
pub const DIMENSIONS: usize = 384;

/// The file or folder named by an environment variable. Panics if it's unset or missing,
/// so a test that needs it can't pass by skipping.
pub fn env_path(var: &str) -> PathBuf {
    let path =
        PathBuf::from(std::env::var_os(var).unwrap_or_else(|| panic!("set {var}; see TESTING.md")));
    assert!(path.exists(), "{var}: {} doesn't exist", path.display());
    path
}

// The test models, under the folder `TENUIS_MODELS` (scripts/download-models.sh).
pub const E5: &str =
    "multilingual-e5-small/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx";
pub const MINILM: &str =
    "ms-marco-MiniLM-L6-v2/233902d25c440f23af6f7d6e94d2946bac0bee0a/onnx/model_quint8_avx2.onnx";
pub const MOBILENET: &str =
    "mobilenetv2-12/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a/mobilenetv2-12.onnx";

pub fn model_path(model: &str) -> PathBuf {
    let path = env_path("TENUIS_MODELS").join(model);
    assert!(path.exists(), "{} doesn't exist", path.display());
    path
}

/// A model's inputs, and the outputs Python's ONNX Runtime gives for them
/// (scripts/reference.py).
///
/// Read from the folder `TENUIS_REFERENCE`, or else from the saved files, which were made on
/// one PC (Intel Core i7-12700K). Other processors can give slightly different outputs.
pub fn load_reference(name: &str, model: &str) -> (Value, Vec<f32>) {
    let folder = match std::env::var_os("TENUIS_REFERENCE") {
        Some(_) => env_path("TENUIS_REFERENCE"),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
    };
    let inputs = std::fs::read(folder.join(format!("{name}.json"))).unwrap();
    let inputs: Value = serde_json::from_slice(&inputs).unwrap();
    assert_eq!(inputs["model"], model);
    let bytes = std::fs::read(folder.join(format!("{name}.f32"))).unwrap();
    let (values, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty() && !values.is_empty());
    let outputs = values.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (inputs, outputs)
}

pub fn integers(value: &Value) -> Vec<i64> {
    let values = value.as_array().unwrap();
    values.iter().map(|v| v.as_i64().unwrap()).collect()
}

/// A text for the E5 model.
pub struct Text {
    pub text: String,
    pub tokens: Vec<i64>,
    pub vector: Vec<f32>,
}

pub fn load_texts() -> Vec<Text> {
    let (inputs, outputs) = load_reference("e5", E5);
    let texts = inputs["texts"].as_array().unwrap();
    let (vectors, rest) = outputs.as_chunks::<DIMENSIONS>();
    assert!(rest.is_empty());
    assert_eq!(texts.len(), vectors.len());
    let rows = texts.iter().zip(vectors);
    rows.map(|(text, vector)| Text {
        text: text["text"].as_str().unwrap().to_string(),
        tokens: integers(&text["tokens"]),
        vector: vector.to_vec(),
    })
    .collect()
}

/// One text's vector, made as scripts/reference.py does: one text per run, the mean of the
/// token vectors, scaled to length 1.
pub fn embed(session: &Session, tokens: &[i64]) -> Vec<f32> {
    let shape = [1, tokens.len()];
    let input = |data| Tensor::from_i64(&shape, data).unwrap();
    let ids = input(tokens.to_vec());
    let mask = input(vec![1; tokens.len()]);
    let types = input(vec![0; tokens.len()]);
    let outputs = session
        .run(&[
            ("input_ids", &ids),
            ("attention_mask", &mask),
            ("token_type_ids", &types),
        ])
        .unwrap();
    assert_eq!(outputs[0].shape(), [1, tokens.len(), DIMENSIONS]);

    let mut vector = vec![0f32; DIMENSIONS];
    let (token_vectors, _) = outputs[0].as_f32().unwrap().as_chunks::<DIMENSIONS>();
    for token in token_vectors {
        for (sum, value) in vector.iter_mut().zip(token) {
            *sum += value;
        }
    }
    // The mask is all ones, so the mean is over every token.
    for sum in &mut vector {
        *sum /= tokens.len() as f32;
    }
    let length = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    vector.iter().map(|v| v / length).collect()
}
