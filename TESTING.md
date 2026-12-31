# Testing tenuis

## Run the tests

| Where | Command |
|---|---|
| Any machine, basic tests only | `cargo test` |
| Windows (in Git Bash), Linux x86-64 | `./scripts/test.sh` |
| Mac with Apple silicon | `./scripts/test-mac.sh` |
| Linux in Docker, no Rust needed | `./scripts/test-linux-docker.sh` |

You need Rust 1.88 or newer. The first run downloads the test models (155 MB) and Microsoft's ONNX Runtime, and checks both against known checksums.

Add `--python` to `test.sh` to compare tenuis with Python's ONNX Runtime on your own machine. This is the strict check, and it needs Python 3.12 to 3.14. `test-mac.sh` always does it.

To run the tests with `cargo` yourself, set these variables and use `cargo test --release -- --include-ignored`. A test fails if a variable it needs isn't set.

| Variable | Points to |
|---|---|
| `TENUIS_ORT_LIB` | The ONNX Runtime 1.32.0 library |
| `TENUIS_OLD_ORT_LIB` | A 1.17 library, to test that old versions are refused |
| `TENUIS_MODELS` | The folder that `scripts/download-models.sh` prints |

## What is tested

- **Loading, errors, tensors and sessions:** `tests/runtime*.rs`, `tests/session.rs`, `tests/telemetry_unix.rs` and the unit tests in `src/`.
- **Documentation:** `cargo test` builds the code samples in the API documentation, and `test.sh` without arguments also runs `examples/search.rs`.
- **Data types** (`tests/data_types.rs`): tiny models take every supported type in and give it back, converted by ONNX Runtime and unchanged.
- **Memory** (`tests/memory.rs`, Linux only): repeating the same work, errors included, must not take more and more memory.
- **Numbers** (`tests/parity.rs`): tenuis must give the same outputs as Python's ONNX Runtime of the same version, to within 0.00001, for three models:

  | Model | Test | Size | License |
  |---|---|---|---|
  | [Multilingual E5 small](https://huggingface.co/Xenova/multilingual-e5-small), text embeddings | 44 texts in about 20 languages, one at a time | 118 MB | see its page |
  | [MiniLM-L6 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), search ranking | 12 question and passage pairs, in one padded batch | 23 MB | Apache 2.0 |
  | [MobileNetV2](https://huggingface.co/onnxmodelzoo/mobilenetv2-12), image classification | 3 computed patterns, in one batch | 14 MB | Apache 2.0 |

Without `--python`, the outputs are compared with saved ones from one PC with an Intel Core i7-12700K (`tests/fixtures/`). ONNX Runtime gives slightly different numbers on different processors, even among PCs, so those tests can fail on another machine without tenuis being wrong. Check with `--python` before looking for a bug. For E5, the largest difference measured in one output number was 0.019, between that PC and an Apple M3 Pro.

## Tests on GitHub

`.github/workflows/test.yml` runs everything with `--python` on GitHub's Windows, Linux and Mac machines when `main` changes. To start it by hand, open the **Actions** tab, choose **Tests**, then **Run workflow**. In a fork, enable Actions first.

Each run shows a summary, and keeps its log and the vectors it made for 30 days under **Artifacts**.

## If a test fails

| What failed | What it means |
|---|---|
| A test in `parity.rs` with `--python` | tenuis differs from Python on the same machine: probably a bug |
| The same tests without `--python` | Probably the processor; try `--python` |
| Only a `reference: ... maximum difference from the saved outputs` line shows a difference | Information, not a failure |
| A download, checksum or install step | Try again; if it keeps failing, the file or its address changed |

## Add your own texts

1. Add lines to `tests/fixtures/e5.texts.txt` or `minilm.pairs.txt`. E5 expects each text to start with `query: ` or `passage: `. A MiniLM line is a question, a tab and a passage.
2. Make the saved files again. They will match your processor, so say which one it is in `tests/fixtures/README.md`:

   ```
   ./scripts/python-reference.sh "$(./scripts/download-models.sh)" tests/fixtures --texts tests/fixtures
   ```

3. Run `./scripts/test.sh --python`.

To try texts without changing the repo, copy the two `.txt` files to another folder, edit them there, and point the tests at it:

```
./scripts/python-reference.sh "$(./scripts/download-models.sh)" target/mine --texts my-texts
TENUIS_REFERENCE="$PWD/target/mine" ./scripts/test.sh --test parity
```

## Test another model

Each model needs its own inputs, so it needs its own test. MobileNetV2 is the simplest one to copy:

1. Add the model, with its revision and SHA-256, to `scripts/download-models.sh`.
2. Add a function that makes its inputs and one that runs it to `scripts/reference.py`, and list them in `REFERENCES`.
3. Add its path to `tests/common/mod.rs` and a test to `tests/parity.rs`.
4. Make the saved files again, as above.

## Memory check

`./scripts/test-linux-docker.sh --memory` runs `tests/memory.rs` under [Valgrind](https://valgrind.org), which finds leaks of any size and invalid memory access. Run it after changing code that calls ONNX Runtime. `scripts/linux/valgrind.supp` lists the reports it ignores, which come from Linux's library loader and ONNX Runtime itself; a new ONNX Runtime version may need others.

## Thread check

`./scripts/test-linux-docker.sh --threads` runs `tests/threads.rs` under [Helgrind](https://valgrind.org/docs/manual/hg-manual.html), which looks for threads that use the same memory without coordinating. Run it after changing code that calls ONNX Runtime, and for each new ONNX Runtime version. It covers runs that use one thread each. Helgrind can't follow ONNX Runtime's own thread pool, and reports hundreds of places in it even when no session is shared. [How thread safety was tested](THREAD-SAFETY.md) has the results and the steps for another release.

## Telemetry check

Microsoft's Linux and Mac builds of ONNX Runtime upload telemetry by default, and tenuis turns that off. These commands check that it stays off: `./scripts/test-mac.sh --telemetry` and `./scripts/test-linux-docker.sh --telemetry`. Run them once for each new ONNX Runtime version, on your own machine. They can't run on GitHub's, because ONNX Runtime turns telemetry off by itself there.
