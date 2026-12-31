use std::fmt;
use std::path::PathBuf;

/// Why a call into tenuis failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The runtime path was relative or a bare file name.
    #[non_exhaustive]
    RuntimePathNotAbsolute {
        /// The path that was given.
        path: PathBuf,
    },
    /// The file at the runtime path is missing, or isn't a usable ONNX Runtime library.
    #[non_exhaustive]
    RuntimeLoad {
        /// The path that was given.
        path: PathBuf,
        /// What went wrong, for people to read.
        reason: String,
    },
    /// The runtime is older than the minimum version tenuis supports.
    #[non_exhaustive]
    RuntimeTooOld {
        /// The path that was given.
        path: PathBuf,
        /// The library's version.
        found: String,
        /// The oldest version tenuis accepts.
        minimum: &'static str,
    },
    /// This process already uses a runtime from a different path. It can't change.
    #[non_exhaustive]
    RuntimeAlreadyLoaded {
        /// The path in use.
        loaded: PathBuf,
        /// The path that was given.
        requested: PathBuf,
    },
    /// An argument was rejected before reaching ONNX Runtime.
    #[non_exhaustive]
    InvalidInput {
        /// What was wrong, for people to read.
        reason: String,
    },
    /// A model input or output isn't a dense tensor of a supported data type.
    #[non_exhaustive]
    Unsupported {
        /// The input's or output's name.
        name: String,
    },
    /// ONNX Runtime reported an error, such as a file that isn't a model, or an input with the
    /// wrong name, data type or shape.
    #[non_exhaustive]
    Ort {
        /// ONNX Runtime's message.
        message: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::RuntimePathNotAbsolute { path } => write!(
                f,
                "the ONNX Runtime path must be absolute, got \"{}\"",
                path.display()
            ),
            Error::RuntimeLoad { path, reason } => write!(
                f,
                "could not load ONNX Runtime from \"{}\": {reason}",
                path.display()
            ),
            Error::RuntimeTooOld {
                path,
                found,
                minimum,
            } => write!(
                f,
                "ONNX Runtime {found} at \"{}\" is too old; tenuis needs {minimum} or newer",
                path.display()
            ),
            Error::RuntimeAlreadyLoaded { loaded, requested } => write!(
                f,
                "cannot load ONNX Runtime from \"{}\": this process already uses \"{}\"",
                requested.display(),
                loaded.display()
            ),
            Error::InvalidInput { reason } => write!(f, "invalid input: {reason}"),
            Error::Unsupported { name } => write!(
                f,
                "model value \"{name}\" is not a dense tensor of a supported data type"
            ),
            Error::Ort { message } => write!(f, "ONNX Runtime error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_old_names_version_path_and_minimum() {
        let e = Error::RuntimeTooOld {
            path: "/x/ort.so".into(),
            found: "1.17.1".into(),
            minimum: "1.32.0",
        };
        for part in ["/x/ort.so", "1.17.1", "1.32.0"] {
            assert!(e.to_string().contains(part), "{e}");
        }
    }
}
