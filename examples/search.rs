//! Semantic search: finds the passage closest in meaning to each query, across languages.
//! It always gives the closest one, even when none is a good match.
//!
//!     cargo run --release --example search -- ONNX_RUNTIME_LIBRARY E5_MODEL
//!
//! The model is multilingual E5 small. `scripts/download-models.sh` downloads it.
//!
//! The model takes token ids, not text, and tenuis doesn't split text into tokens. This
//! example uses texts that were split beforehand (tests/fixtures/e5.json). For your own texts,
//! use a tokenizer such as the `tokenizers` crate with the model's `tokenizer.json`.

use std::error::Error;
use tenuis::{Runtime, Session, Tensor};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let (Some(library), Some(model)) = (args.next(), args.next()) else {
        return Err("usage: search ONNX_RUNTIME_LIBRARY E5_MODEL".into());
    };

    // tenuis only accepts a full path to the library, so that it can't pick up another one.
    let runtime = Runtime::load(std::path::absolute(library)?)?;
    let session = Session::builder(&runtime).load(model)?;
    println!("ONNX Runtime {}", runtime.version());

    let mut queries = Vec::new();
    let mut passages = Vec::new();
    for (text, tokens) in saved_texts()? {
        let vector = embed(&session, tokens)?;
        // This model needs to be told which is which, so every text starts with one of these.
        if let Some(query) = text.strip_prefix("query: ") {
            queries.push((query.to_string(), vector));
        } else if let Some(passage) = text.strip_prefix("passage: ") {
            passages.push((passage.to_string(), vector));
        }
    }

    for (query, vector) in &queries {
        let scored = passages.iter().map(|(text, v)| (dot(vector, v), text));
        let (score, best) = scored
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or("no passages")?;
        let best: String = best.chars().take(80).collect();
        println!("\n{query}\n  {score:.3}  {best}");
    }
    Ok(())
}

/// Turns a text into a vector. Texts with similar meanings get similar vectors.
fn embed(session: &Session, tokens: Vec<i64>) -> Result<Vec<f32>, Box<dyn Error>> {
    let count = tokens.len();
    let shape = [1, count]; // one text
    let ids = Tensor::from_i64(&shape, tokens)?;
    let mask = Tensor::from_i64(&shape, vec![1; count])?; // every token counts
    let types = Tensor::from_i64(&shape, vec![0; count])?; // not every model has this input
    let outputs = session.run(&[
        ("input_ids", &ids),
        ("attention_mask", &mask),
        ("token_type_ids", &types),
    ])?;

    // The output has a vector for each token. The text's vector is their average, scaled to
    // length 1. Scaling makes dividing by the number of tokens unnecessary.
    let token_vectors = outputs[0].as_f32().ok_or("expected f32")?;
    let size = outputs[0].shape()[2];
    let mut vector = vec![0.0; size];
    for token in token_vectors.chunks_exact(size) {
        for (sum, value) in vector.iter_mut().zip(token) {
            *sum += value;
        }
    }
    let length = dot(&vector, &vector).sqrt();
    vector.iter_mut().for_each(|value| *value /= length);
    Ok(vector)
}

/// For vectors of length 1, this is how similar they are: 1 means the same direction.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Texts and their token ids.
type Texts = Vec<(String, Vec<i64>)>;

fn saved_texts() -> Result<Texts, Box<dyn Error>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/e5.json");
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let texts = saved["texts"].as_array().ok_or("no texts")?.iter();
    let read = |text: &serde_json::Value| {
        let tokens = text["tokens"].as_array()?.iter().map(|t| t.as_i64());
        Some((
            text["text"].as_str()?.to_string(),
            tokens.collect::<Option<_>>()?,
        ))
    };
    Ok(texts.map(read).collect::<Option<_>>().ok_or("bad texts")?)
}
