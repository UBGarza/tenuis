# tenuis

A minimal, inference-only Rust interface to Microsoft ONNX Runtime.

tenuis loads an ONNX Runtime library that you supply, from a path you give. It runs ONNX models on dense tensors and returns the outputs as Rust-owned buffers. It doesn't download anything, tokenize text or know about particular model architectures.

It runs models on the CPU, on Windows (x86-64), Linux (x86-64) and macOS (Apple silicon).

**Status:** 0.1.0 is the first release, and the API can still change. CPU inference works on Windows, Linux and Apple silicon Macs, and matches Python's ONNX Runtime with three models: text embeddings, search ranking and image classification.

You need ONNX Runtime 1.32.0 or newer, for example from [Microsoft's releases](https://github.com/microsoft/onnxruntime/releases), and Rust 1.88 or newer. tenuis refuses older versions of ONNX Runtime, and has only been tested with 1.32.0. A program can use only one ONNX Runtime library. Intel Macs aren't supported.

tenuis isn't on crates.io. Add it to your `Cargo.toml` from GitHub:

```toml
[dependencies]
tenuis = { git = "https://github.com/UBGarza/tenuis", tag = "v0.1.0" }
```

Then load a model and run it:

```rust
use tenuis::{Runtime, Session, Tensor};

let runtime = Runtime::load("/opt/onnxruntime/lib/libonnxruntime.so")?; // always an absolute path
let session = Session::builder(&runtime).load("model.onnx")?;
let ids = Tensor::from_i64(&[1, 3], vec![0, 41, 2])?;
let outputs = session.run(&[("input_ids", &ids)])?;
```

Microsoft's official Linux and macOS builds upload telemetry by default. tenuis turns it off, which on those systems includes setting an environment variable. See [`Runtime::load`](src/runtime.rs).

## Example

[`examples/search.rs`](examples/search.rs) searches texts by meaning, across languages. For the query "comment réparer un vélo" it finds the passage about repairing a puncture. On Linux or macOS:

```
model="$(./scripts/download-models.sh)/multilingual-e5-small/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx"
cargo run --release --example search -- /path/to/libonnxruntime.so "$model"
```

On Windows, run the same in Git Bash, with the path to `onnxruntime.dll`.

To read the API documentation, run `cargo doc --no-deps --open`.

## tenuis or ort?

[`ort`](https://github.com/pykeio/ort) is the established Rust library for ONNX Runtime, and **it's the better choice for most projects**. tenuis does much less, on purpose.

Use `ort` if you want any of these, which tenuis doesn't have:

- GPUs or other accelerators.
- ONNX Runtime downloaded and set up for you.
- Training, custom operators, or inputs and outputs that aren't plain tensors.
- The fastest handling of very large inputs and outputs. tenuis copies them, `ort` doesn't have to.
- A library that many other projects already use.

Consider tenuis if these matter more to you:

- **Little code to review:** about 1,300 lines plus generated bindings, and one direct dependency.
- **You decide which ONNX Runtime is loaded:** always from a full path you give, never downloaded or searched for.
- **Telemetry is always off,** with Microsoft's official builds too.
- **One session can run on several threads at once,** which ONNX Runtime says it supports. `ort` deliberately doesn't allow it, because it has caused crashes and wrong results, mainly with GPUs. tenuis has only tested it on the CPU: see [how thread safety was tested](THREAD-SAFETY.md).

**Speed isn't a reason to choose either one for typical models.** Both use the same engine, and with three small text and image models they were equally fast. With large inputs `ort` is faster: tenuis's copying added about 2 ms for 4.9 MB of data going in and out. Those times are from one Windows PC.

**Support:** I built tenuis for my own projects and share it as is. Bug reports are welcome, but I may not answer or fix everything. If you need a library with active support, use `ort`.

## Running the tests on a Mac

You need an Apple silicon Mac (M1 or later).

1. Install Rust with the official installer from [rustup.rs](https://rustup.rs), and press Enter to accept the standard installation:

   ```
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   ```

2. Load Rust into the current Terminal window and check the version, which must be 1.88 or newer. If it's older, run `rustup update`.

   ```
   . "$HOME/.cargo/env"
   rustc --version
   ```

3. Install Python 3.12, 3.13 or 3.14, for example from [python.org](https://www.python.org/downloads/), if you don't have it. The tests compare tenuis with it.

4. Install Apple's command line tools, if you don't have them:

   ```
   xcode-select --install
   ```

5. Clone the repository:

   ```
   git clone https://github.com/UBGarza/tenuis.git
   cd tenuis
   ```

6. Run the tests and the telemetry check. Include the `./scripts/` part, or the shell won't find the script.

   ```
   ./scripts/test-mac.sh
   ```

The first run downloads the test models (155 MB) and ONNX Runtime. The telemetry check needs an administrator account, because it reads the system log. To run only one part, add `--tests` or `--telemetry`.

The script ends with a summary, which it also saves in `target/mac/summary.txt`. If something fails, the full output is in `target/mac`.

## Testing

[The testing guide](TESTING.md) covers Windows and Linux, the tests on GitHub, and how to add your own texts or models.

## Contributing and security

[How to contribute](CONTRIBUTING.md) covers bug reports and changes. Report security problems privately, as [the security page](SECURITY.md) explains. It also says what tenuis trusts.

## License

tenuis is available under the [MIT license](LICENSE).

The generated bindings in `src/sys` are made from Microsoft's ONNX Runtime headers, which have [their own MIT license](bindings/onnxruntime-1.32.0/LICENSE). ONNX Runtime and the models you use aren't part of tenuis and have their own licenses.
