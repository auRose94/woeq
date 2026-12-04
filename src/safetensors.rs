//! Reading a Hugging Face checkpoint: a directory of SafeTensors shards, or one file.
//!
//! What the Python encoder reads of a source: the shapes and dtypes from the headers,
//! `config.json`, the weights of one tensor at a time. Float16, bfloat16, float32 and
//! float64 tensors are read; anything else, blockwise float8 among them, is refused by
//! name, since the Python package dequantizes those and this does not.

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
}

impl Stored {
    fn parse(tensor: &str, dtype: &str) -> Result<Stored> {
        match dtype {
            "F16" => Ok(Stored::Float16),
            "BF16" => Ok(Stored::BFloat16),
            "F32" => Ok(Stored::Float32),
            "F64" => Ok(Stored::Float64),
            other => Err(Error::Unsupported(format!(
                "tensor {tensor:?} is stored as {other}, which this encoder does not read"
            ))),
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Stored::Float16 | Stored::BFloat16 => 2,
            Stored::Float32 => 4,
            Stored::Float64 => 8,
        }
    }

    /// The name the archive records for it, as `torch_dtype_name` gives it.
    pub fn name(self) -> &'static str {
        match self {
            Stored::Float16 => "float16",
            Stored::BFloat16 => "bfloat16",
            Stored::Float32 => "float32",
            Stored::Float64 => "float64",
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
