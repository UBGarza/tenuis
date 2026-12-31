# Contributing

Bug reports, fixes and documentation improvements are welcome. For security problems, follow [SECURITY.md](SECURITY.md) instead.

## Before you add a feature

tenuis stays small on purpose. **Open an issue first**, so you don't spend time on something that won't be merged. A new feature should be needed for at least one of these:

- running ordinary ONNX models
- correct results or memory safety
- a supported platform
- a use that many projects have, with an example
- a speed gain that you measured

Downloading ONNX Runtime, splitting text into tokens, decoding images, training and code for particular models belong in other crates.

## Report a bug

Include the versions of tenuis, ONNX Runtime and Rust, your operating system and processor, the full error message, and the smallest code that shows the problem. For a wrong result, say what Python's ONNX Runtime gives **on the same machine**, because results differ slightly between processors.

## Make a change

1. Add a test that fails without your change.
2. Run the tests. The first run downloads the test models (155 MB) and ONNX Runtime. [The testing guide](TESTING.md) covers each system.

   ```
   ./scripts/test.sh
   ```

3. Run the checks that GitHub runs:

   ```
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   ```

4. If you changed code that calls ONNX Runtime, also run the memory and thread checks, which need Docker:

   ```
   ./scripts/test-linux-docker.sh --memory
   ./scripts/test-linux-docker.sh --threads
   ```

5. Open a pull request that says what changed and why. Keep it to one subject.

## Rules for the code

- **Rust 1.88** must be able to build it. GitHub's Linux tests use that version.
- **`unsafe`** stays in `src/runtime.rs`, `src/session.rs` and `src/sys/`. Each use needs a `SAFETY` comment that says why it's correct.
- **Dependencies:** `libloading` is the only one. A new one needs a very good reason.
- **Bindings:** never edit `src/sys/windows.rs` or `src/sys/unix.rs` by hand. `scripts/generate-bindings.sh` makes them.
- **Documentation:** every public item needs a comment.
- **Tolerance:** never loosen the numeric tolerance to make a test pass. ONNX Runtime's results differ between processors, so compare on the same machine instead.
- **Big design changes** need an issue first, with the reasons and the alternatives.

## License

By contributing, you agree that your contribution is available under the project's [MIT license](LICENSE).
