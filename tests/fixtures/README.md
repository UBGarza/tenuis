# Test data

What Python's ONNX Runtime 1.32.0 produces with three models. `tests/parity.rs` checks that tenuis gives the same numbers.

| Model | Inputs | Outputs (little-endian float32) |
|---|---|---|
| Multilingual E5 small, text embeddings | `e5.json`, made from `e5.texts.txt` | `e5.f32`: 384 per text |
| MiniLM-L6 cross-encoder, search ranking | `minilm.json`, made from `minilm.pairs.txt` | `minilm.f32`: one score per pair |
| MobileNetV2, image classification | `mobilenet.json`: only a count, because the images are computed patterns | `mobilenet.f32`: 1000 scores per image |

Edit only the two `.txt` files by hand. The models themselves aren't here: `scripts/download-models.sh` downloads them.

`types.onnx` and `unsupported.onnx` are tiny models for `tests/data_types.rs`, made by `scripts/make-test-models.py`.

The saved outputs were made on an Intel Core i7-12700K. Other processors, including other PCs, can give slightly different numbers, so the strict check compares with outputs made on the same machine. [The testing guide](../../TESTING.md) explains how, and how to add texts.
