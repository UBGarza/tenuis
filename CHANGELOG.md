# Changelog

Versions follow [Cargo's rules for compatible versions](https://doc.rust-lang.org/cargo/reference/semver.html). Before 1.0, a new minor version (0.2.0) can break existing code, and a new patch version (0.1.2) doesn't.

## 0.1.1 (2026-12-31)

The first version on crates.io. The library is the same as in 0.1.0.

## 0.1.0 (2026-12-30)

The first release, on GitHub only.

- Loads ONNX Runtime 1.32.0 or newer from an absolute path, and turns its telemetry off.
- Runs ONNX models on the CPU, on Windows (x86-64), Linux (x86-64) and macOS (Apple silicon).
- Takes and returns dense tensors of `f32`, `i32`, `i64` and 16-bit floats.
