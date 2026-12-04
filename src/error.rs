//! Errors shared by the crate.

use std::fmt;
use std::io;

#[derive(Debug)]
pub enum Error {
    /// A file could not be read or written.
    Io(io::Error),
    /// The manifest is not valid JSON or does not have the shape of a waeq manifest.
    Json(serde_json::Error),
    /// The file is not a .waeq archive, or an entry's metadata contradicts its payload.
    Format(String),
    /// The archive uses a codec, dtype or trajectory mode this crate cannot decode yet.
    Unsupported(String),
    /// No entry or member carries that name.
    NotFound(String),
    /// A HIP call failed, or the GPU could not do what was asked of it.
    Gpu(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Json(e) => write!(f, "invalid manifest: {e}"),
            Error::Format(msg) => write!(f, "not a readable .waeq archive: {msg}"),
            Error::Unsupported(msg) => write!(f, "not supported by this decoder: {msg}"),
            Error::NotFound(name) => write!(f, "no tensor named {name:?} in the archive"),
            Error::Gpu(msg) => write!(f, "the GPU could not: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
