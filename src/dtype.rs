//! The dtypes an archive stores its arrays in, and the dtypes a tensor can be decoded to.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Storage dtype of one payload array (little-endian), as the manifest names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    Float16,
    Float32,
    Float64,
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
}

impl Dtype {
    pub fn parse(name: &str) -> Result<Dtype> {
        Ok(match name {
            "float16" => Dtype::Float16,
            "float32" => Dtype::Float32,
            "float64" => Dtype::Float64,
            "int8" => Dtype::Int8,
            "uint8" => Dtype::Uint8,
            "int16" => Dtype::Int16,
            "uint16" => Dtype::Uint16,
            "int32" => Dtype::Int32,
            "uint32" => Dtype::Uint32,
            other => return Err(Error::Unsupported(format!("array dtype {other:?}"))),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::Float16 => "float16",
            Dtype::Float32 => "float32",
            Dtype::Float64 => "float64",
            Dtype::Int8 => "int8",
            Dtype::Uint8 => "uint8",
            Dtype::Int16 => "int16",
            Dtype::Uint16 => "uint16",
            Dtype::Int32 => "int32",
            Dtype::Uint32 => "uint32",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Dtype::Float16 | Dtype::Int16 | Dtype::Uint16 => 2,
            Dtype::Float32 | Dtype::Int32 | Dtype::Uint32 => 4,
            Dtype::Float64 => 8,
            Dtype::Int8 | Dtype::Uint8 => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Dtype::Float16 | Dtype::Float32 | Dtype::Float64)
    }
}

/// Dtype a decoded tensor is produced in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutDtype {
    Float16,
    BFloat16,
    Float32,
    Float64,
}

impl OutDtype {
    /// Accepts the names the Python package uses and the short forms `f16`, `bf16`, `f32`, `f64`.
    pub fn parse(name: &str) -> Result<OutDtype> {
        Ok(match name {
            "float16" | "f16" | "fp16" | "half" => OutDtype::Float16,
            "bfloat16" | "bf16" => OutDtype::BFloat16,
            "float32" | "f32" => OutDtype::Float32,
            "float64" | "f64" => OutDtype::Float64,
            other => return Err(Error::Unsupported(format!("output dtype {other:?}"))),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            OutDtype::Float16 => "float16",
            OutDtype::BFloat16 => "bfloat16",
            OutDtype::Float32 => "float32",
            OutDtype::Float64 => "float64",
        }
    }

    pub fn size(self) -> usize {
        match self {
            OutDtype::Float16 | OutDtype::BFloat16 => 2,
            OutDtype::Float32 => 4,
            OutDtype::Float64 => 8,
        }
    }
}
