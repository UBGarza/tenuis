//! A minimal, inference-only, safe Rust interface to the Microsoft ONNX Runtime C API.
//!
//! tenuis loads an ONNX Runtime library that you supply, runs ONNX models on dense tensors, and
//! returns the outputs as Rust-owned data. It runs on the CPU. It doesn't download anything,
//! split text into tokens, decode images or know about particular models.
//!
//! ```no_run
//! use tenuis::{Runtime, Session, Tensor};
//!
//! # fn main() -> Result<(), tenuis::Error> {
//! let runtime = Runtime::load("/opt/onnxruntime/lib/libonnxruntime.so")?;
//! let session = Session::builder(&runtime).load("model.onnx")?;
//!
//! // What the model takes and gives.
//! for value in session.inputs().iter().chain(session.outputs()) {
//!     println!("{}: {:?} {:?}", value.name(), value.data_type(), value.shape());
//! }
//!
//! let ids = Tensor::from_i64(&[1, 3], vec![0, 41, 2])?; // 1 row of 3 numbers
//! let outputs = session.run(&[("input_ids", &ids)])?;
//! let scores = outputs[0].as_f32().expect("this model gives f32");
//! # Ok(())
//! # }
//! ```
//!
//! `examples/search.rs` is a complete program that searches texts by meaning.
//!
//! # Requirements
//!
//! - **ONNX Runtime 1.32.0 or newer,** for example from
//!   [Microsoft's releases](https://github.com/microsoft/onnxruntime/releases). Older versions
//!   are refused. tenuis is tested with 1.32.0; newer versions are accepted but untested.
//! - **Rust 1.88 or newer.**
//! - **Windows or Linux on x86-64, or macOS on Apple silicon.** Intel Macs aren't supported,
//!   and other systems are untested.
//!
//! Your program is responsible for shipping the library and passing its full path to
//! [`Runtime::load`]. A process can use only one ONNX Runtime library.
//!
//! # Trust
//!
//! Loading a library runs its code, and ONNX Runtime reads model files with native code. Only
//! load libraries and models that you trust.
//!
//! # Threads
//!
//! Threads can share one [`Session`] and run it at the same time. ONNX Runtime says it
//! supports this, and tenuis has tested it on the CPU. The repository's `THREAD-SAFETY.md` says
//! how, and what the tests couldn't show.
//!
//! # Telemetry
//!
//! Microsoft's official builds of ONNX Runtime have telemetry on by default. tenuis turns it
//! off. On Linux and macOS that includes setting an environment variable: see
//! [`Runtime::load`].
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod error;
#[allow(unsafe_code)]
mod runtime;
#[allow(unsafe_code)]
mod session;
#[allow(unsafe_code)]
mod sys;
mod tensor;

pub use error::Error;
pub use runtime::Runtime;
pub use session::{Device, Session, SessionBuilder, ValueInfo};
pub use tensor::{DataType, F16, Tensor};
