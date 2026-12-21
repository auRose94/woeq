//! WoEQ, weights over equations: a decoder for `.waeq` archives written by the Python
//! package [waeq](https://github.com/auRose94/waeq).
//!
//! An archive stores no weight matrix as numbers. Every 512-weight page is a small
//! monotone curve plus bit-packed coordinates, and each layer group also has a
//! continuous depth trajectory. This crate reads the container, verifies the payload's
//! hash and synthesizes tensors from those equations, bit for bit as the Python
//! decoder computes them with torch on a CPU.
//!
//! # Layout
//!
//! - [container]: the archive, its manifest and positional array reads
//! - [spline], [quantile]: the curve a page is stored as
//! - [trajectory]: the weights that combine a group's basis tensors into one member
//! - [decode]: the codec dispatch that ties them together
//! - [record]: the page curve record, a page's knots as 67, 73 or 35 bits
//! - [encode], [fit], [safetensors]: the encoder: a checkpoint fitted to those curves and written as an archive
//! - [bits], [convert], [lookup]: the primitives everything else shares
//! - [pages]: the page-coded tensors of an archive and where their pages lie, for a backend that reads them in place
//! - [hip]: multiplying from those pages on a GPU through HIP, behind the `hip` feature
//!
//! # Example
//!
//! ```no_run
//! use woeq::container::Archive;
//! use woeq::decode::{decode_named, DecodeOptions};
//! use woeq::dtype::OutDtype;
//!
//! let archive = Archive::open("flint-v1.1-waeq-pchip-6bit.waeq")?;
//! assert!(archive.verify()?);
//! let options = DecodeOptions::new(OutDtype::BFloat16).with_workers(16);
//! let lm_head = decode_named(&archive, "lm_head.weight", &options)?;
//! assert_eq!(lm_head.dtype, OutDtype::BFloat16);
//! # Ok::<(), woeq::Error>(())
//! ```

pub mod bits;
pub mod container;
pub mod convert;
pub mod decode;
pub mod dtype;
pub mod encode;
pub mod error;
pub mod fit;
pub mod group;
#[cfg(feature = "hip")]
pub mod hip;
pub mod lookup;
pub mod nn;
pub mod pages;
pub mod parallel;
pub mod pyjson;
pub mod quantile;
pub mod record;
#[cfg(feature = "hip")]
pub mod runner;
pub mod safetensors;
pub mod spline;
pub mod tensor;
pub mod trajectory;

pub use container::Archive;
pub use decode::{DecodeOptions, decode_entry, decode_member, decode_named};
pub use dtype::{Dtype, OutDtype};
pub use error::{Error, Result};
pub use tensor::Tensor;
