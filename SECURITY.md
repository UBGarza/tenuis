# Security

## Report a vulnerability

**Please don't open a public issue.** On GitHub, open this repository's **Security** tab and choose **Report a vulnerability**. Only the maintainers can see the report. If that button isn't there, open an issue that only asks for a private way to report, without any details.

Include what you can of:

- the versions of tenuis, ONNX Runtime and Rust, and your operating system
- what happens, and what an attacker could do with it
- the smallest code or model that shows it

tenuis is maintained in spare time, so there's no promised response time. Please allow time for a fix before you publish the details. Fixes go into the newest version only.

## What counts

**Report here:**

- Safe Rust code that causes invalid memory access or a data race through tenuis.
- tenuis loading a different library than the path it was given, or accepting a version older than its minimum.
- tenuis making a network connection, or leaving ONNX Runtime's telemetry on when the documentation says it's off. Setting `ORT_DISABLE_TELEMETRY` to `0` yourself keeps it on, by design.

**Report to [Microsoft](https://github.com/microsoft/onnxruntime/security):** problems in ONNX Runtime itself, such as a model file that crashes it. If you aren't sure which it is, report it here.

## What tenuis trusts

tenuis is a thin layer over native code. It can't protect you from these:

- **The ONNX Runtime library.** Loading a library runs its code with your program's permissions. Get it from a source you trust, check its checksum, and keep it in a folder where other users can't change anything, because it can load other libraries from there. tenuis checks its version, not who made it.
- **Model files.** ONNX Runtime reads them with native code, inside your program. Only load models you trust, or run them in a separate process with few permissions.
- **Input sizes.** tenuis checks that a tensor's data fits its shape. It doesn't limit how much memory or time a model uses, so limit input from strangers yourself.

Being small makes tenuis easier to review. It doesn't make it secure by itself.

## Dependencies

| Used by tenuis | Version | License |
|---|---|---|
| `libloading` | 0.9.1 | ISC |
| `cfg-if`, through `libloading` | 1.0.5 | MIT or Apache 2.0 |
| `windows-link`, through `libloading`, on Windows | 0.2.1 | MIT or Apache 2.0 |
| ONNX Runtime, which you supply | 1.32.0 or newer | MIT |

These are the versions in `Cargo.lock`; your project may use newer compatible ones. `serde_json` is used only for the tests and the example.
