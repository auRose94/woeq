//! Reading a Hugging Face checkpoint: a directory of SafeTensors shards, or one file.
//!
//! What the Python encoder reads of a source: the shapes and dtypes from the headers,
//! `config.json`, the weights of one tensor at a time. Float16, bfloat16, float32 and
//! float64 tensors are read, and integers and booleans with them, cast as `.float()` casts
//! them: a 1-D tensor passes through as float16 whatever it held, as in the Python package
//! (Qwen4 keeps the head offsets of its n-gram embedding as int64). Anything else,
//! blockwise float8 among them, is refused by name, since the Python package dequantizes
//! those and this does not.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::pyjson;

/// The type a checkpoint stores a tensor as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    Float16,
    BFloat16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Bool,
}

impl Stored {
    fn parse(tensor: &str, dtype: &str) -> Result<Stored> {
        match dtype {
            "F16" => Ok(Stored::Float16),
            "BF16" => Ok(Stored::BFloat16),
            "F32" => Ok(Stored::Float32),
            "F64" => Ok(Stored::Float64),
            "I8" => Ok(Stored::Int8),
            "I16" => Ok(Stored::Int16),
            "I32" => Ok(Stored::Int32),
            "I64" => Ok(Stored::Int64),
            "U8" => Ok(Stored::UInt8),
            "U16" => Ok(Stored::UInt16),
            "U32" => Ok(Stored::UInt32),
            "U64" => Ok(Stored::UInt64),
            "BOOL" => Ok(Stored::Bool),
            other => Err(Error::Unsupported(format!(
                "tensor {tensor:?} is stored as {other}, which this encoder does not read"
            ))),
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Stored::Float16 | Stored::BFloat16 => 2,
            Stored::Float32 | Stored::Int32 | Stored::UInt32 => 4,
            Stored::Float64 | Stored::Int64 | Stored::UInt64 => 8,
            Stored::Int8 | Stored::UInt8 | Stored::Bool => 1,
            Stored::Int16 | Stored::UInt16 => 2,
        }
    }

    /// The name the archive records for it, as `torch_dtype_name` gives it.
    pub fn name(self) -> &'static str {
        match self {
            Stored::Float16 => "float16",
            Stored::BFloat16 => "bfloat16",
            Stored::Float32 => "float32",
            Stored::Float64 => "float64",
            Stored::Int8 => "int8",
            Stored::Int16 => "int16",
            Stored::Int32 => "int32",
            Stored::Int64 => "int64",
            Stored::UInt8 => "uint8",
            Stored::UInt16 => "uint16",
            Stored::UInt32 => "uint32",
            Stored::UInt64 => "uint64",
            Stored::Bool => "bool",
        }
    }

    /// The first `out.len()` elements of `bytes` as float32, as `.float()` casts them.
    pub fn to_f32(self, bytes: &[u8], out: &mut [f32]) {
        let u16_at = |i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        match self {
            Stored::Float16 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = crate::convert::F16(u16_at(i)).to_f32();
                }
            }
            Stored::BFloat16 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = crate::convert::Bf16(u16_at(i)).to_f32();
                }
            }
            Stored::Float32 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let b = &bytes[4 * i..][..4];
                    *slot = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            Stored::Float64 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let b = &bytes[8 * i..][..8];
                    *slot =
                        f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32;
                }
            }
            // Integers round to the nearest float32, as the cast does.
            Stored::Int8 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = bytes[i] as i8 as f32;
                }
            }
            Stored::Int16 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as f32;
                }
            }
            Stored::Int32 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let b = &bytes[4 * i..][..4];
                    *slot = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32;
                }
            }
            Stored::Int64 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let b = &bytes[8 * i..][..8];
                    *slot =
                        i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32;
                }
            }
            Stored::UInt8 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = bytes[i] as f32;
                }
            }
            Stored::UInt16 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as f32;
                }
            }
            Stored::UInt32 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let b = &bytes[4 * i..][..4];
                    *slot = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32;
                }
            }
            Stored::UInt64 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let b = &bytes[8 * i..][..8];
                    *slot =
                        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32;
                }
            }
            Stored::Bool => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = f32::from(bytes[i] != 0);
                }
            }
        }
    }
}

/// One tensor of the checkpoint: where its bytes are and what they hold.
#[derive(Debug)]
pub struct Tensor {
    pub stored: Stored,
    pub shape: Vec<u64>,
    shard: usize,
    begin: u64,
}

impl Tensor {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// An open checkpoint.
pub struct Checkpoint {
    /// Its directory, when it was given as one: where `config.json` and the tokenizer live.
    pub dir: Option<PathBuf>,
    pub model_config: Value,
    pub tied_weights: Value,
    /// Every tensor by name, in name order.
    pub tensors: BTreeMap<String, Tensor>,
    shards: Vec<File>,
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Checkpoint> {
        let (dir, shard_paths) = if path.is_file() {
            let parent = path.parent().unwrap_or(Path::new("."));
            let dir = parent
                .join("config.json")
                .is_file()
                .then(|| parent.to_path_buf());
            (dir, vec![path.to_path_buf()])
        } else if path.is_dir() {
            let index_path = path.join("model.safetensors.index.json");
            let shard_paths = if index_path.is_file() {
                let index: Value = serde_json::from_reader(File::open(&index_path)?)?;
                let weight_map = index
                    .get("weight_map")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        Error::Format(format!("{} has no weight map", index_path.display()))
                    })?;
                let mut names: Vec<&str> = weight_map.values().filter_map(Value::as_str).collect();
                names.sort_unstable();
                names.dedup();
                names.into_iter().map(|name| path.join(name)).collect()
            } else {
                let mut names: Vec<PathBuf> = std::fs::read_dir(path)?
                    .filter_map(|entry| entry.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
                    .collect();
                names.sort();
                names
            };
            if shard_paths.is_empty() {
                return Err(Error::Format(format!(
                    "no .safetensors files were found in {}",
                    path.display()
                )));
            }
            (Some(path.to_path_buf()), shard_paths)
        } else {
            return Err(Error::Format(format!(
                "the checkpoint {} does not exist",
                path.display()
            )));
        };

        let model_config = match &dir {
            Some(dir) if dir.join("config.json").is_file() => {
                serde_json::from_reader(File::open(dir.join("config.json"))?)?
            }
            _ => Value::Object(Map::new()),
        };

        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(shard_paths.len());
        for (shard, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path)?;
            let length = file.metadata()?.len();
            let mut size = [0u8; 8];
            file.read_exact_at(&mut size, 0)?;
            let header_len = u64::from_le_bytes(size);
            if 8 + header_len > length {
                return Err(Error::Format(format!(
                    "{} has a header longer than the file",
                    shard_path.display()
                )));
            }
            let mut header = vec![0u8; header_len as usize];
            file.read_exact_at(&mut header, 8)?;
            let header: Value = serde_json::from_slice(&header)?;
            for (name, meta) in header.as_object().into_iter().flatten() {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta.get("dtype").and_then(Value::as_str).unwrap_or("");
                let stored = Stored::parse(name, dtype)?;
                let shape: Vec<u64> = meta
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Error::Format(format!("tensor {name:?} has no shape")))?
                    .iter()
                    .map(|d| {
                        d.as_u64().ok_or_else(|| {
                            Error::Format(format!("tensor {name:?} has a bad shape"))
                        })
                    })
                    .collect::<Result<_>>()?;
                let offsets = meta
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|o| o.len() == 2)
                    .ok_or_else(|| Error::Format(format!("tensor {name:?} has no data offsets")))?;
                let (begin, end) = (
                    offsets[0].as_u64().unwrap_or(0),
                    offsets[1].as_u64().unwrap_or(0),
                );
                let data = 8 + header_len;
                if end < begin || data + end > length {
                    return Err(Error::Format(format!(
                        "tensor {name:?} lies outside {}",
                        shard_path.display()
                    )));
                }
                tensors.insert(
                    name.clone(),
                    Tensor {
                        stored,
                        shape,
                        shard,
                        begin: data + begin,
                    },
                );
            }
            shards.push(file);
        }
        let tied_weights = detect_tied_weights(&tensors, &model_config);
        Ok(Checkpoint {
            dir,
            model_config,
            tied_weights,
            tensors,
            shards,
        })
    }

    /// The bytes of one tensor, as stored.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::NotFound(name.to_string()))?;
        let len = (tensor.numel() * tensor.stored.size() as u64) as usize;
        let mut bytes = vec![0u8; len];
        self.shards[tensor.shard].read_exact_at(&mut bytes, tensor.begin)?;
        Ok(bytes)
    }
}

/// The output heads a checkpoint leaves to its embedding, as `detect_tied_weights` finds
/// them: an ordered object, empty most of the time.
fn detect_tied_weights(tensors: &BTreeMap<String, Tensor>, model_config: &Value) -> Value {
    let text = model_config.get("text_config").unwrap_or(model_config);
    let tied = ["tie_word_embeddings"].iter().any(|key| {
        model_config.get(*key).is_some_and(pyjson::truthy)
            || text.get(*key).is_some_and(pyjson::truthy)
    });
    let mut found = Map::new();
    if !tied {
        return Value::Object(found);
    }
    for (alias, target) in [
        ("lm_head.weight", "model.embed_tokens.weight"),
        ("lm_head.weight", "model.language_model.embed_tokens.weight"),
        ("lm_head.weight", "transformer.wte.weight"),
        ("embed_out.weight", "gpt_neox.embed_in.weight"),
        ("lm_head.weight", "model.decoder.embed_tokens.weight"),
    ] {
        if !tensors.contains_key(alias) && tensors.contains_key(target) {
            found.insert(alias.into(), Value::String(target.into()));
        }
    }
    Value::Object(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_cast_as_float_like_the_encoder_does() {
        let values: [i64; 5] = [0, 211, 160_003_584, 1 << 62, -5];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0f32; values.len()];
        Stored::Int64.to_f32(&bytes, &mut out);
        let want: [f32; 5] = [0.0, 211.0, 160_003_584.0, (1u64 << 62) as f32, -5.0];
        assert!(
            out.iter()
                .zip(want)
                .all(|(got, want)| got.to_bits() == want.to_bits()),
            "{out:?}"
        );
        assert_eq!(Stored::Int64.name(), "int64");
        assert_eq!(Stored::Int64.size(), 8);
        let mut out = vec![0f32; 3];
        Stored::Bool.to_f32(&[1, 0, 2], &mut out);
        assert_eq!(out, [1.0, 0.0, 1.0]);
        assert_eq!(Stored::UInt8.name(), "uint8");
        assert_eq!(Stored::UInt8.size(), 1);
        assert!(matches!(
            Stored::parse("t", "F8_E4M3"),
            Err(Error::Unsupported(message)) if message == "tensor \"t\" is stored as F8_E4M3, which this encoder does not read"
        ));
    }

    #[test]
    fn tied_weights_follow_the_config_and_the_names_present() {
        let shapes: BTreeMap<String, Vec<u64>> =
            [("a", vec![1]), ("model.embed_tokens.weight", vec![2])]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
        let tensors: BTreeMap<String, Tensor> = shapes
            .into_iter()
            .map(|(name, shape)| {
                (
                    name,
                    Tensor {
                        stored: Stored::Float16,
                        shape,
                        shard: 0,
                        begin: 0,
                    },
                )
            })
            .collect();
        let config = serde_json::json!({"tie_word_embeddings": true});
        assert_eq!(
            detect_tied_weights(&tensors, &config),
            serde_json::json!({"lm_head.weight": "model.embed_tokens.weight"})
        );
        let config = serde_json::json!({"tie_word_embeddings": false});
        assert_eq!(
            detect_tied_weights(&tensors, &config),
            serde_json::json!({})
        );
    }
}
