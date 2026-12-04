//! Encoding a checkpoint into an archive: `encode_safetensors_model` of the Python
//! package for the configuration its published archives use, which is page-coded hybrid
//! trajectories (`spline_quantile` pages on an identity spline), the 1-D tensors and the
//! embeddings passed through as float16, and no error compensation. The entries come in
//! the same order and the arithmetic runs in the same order, so the file holds the same
//! bytes as theirs.
//!
//! It is written in place, and never holds more than one tensor: the offsets of the
//! payload's arrays all follow from the shapes, so the manifest is laid down first with a
//! placeholder where the payload's hash goes, the payload streams in behind it, and the
//! hash is patched into the manifest at the end.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::convert::F16;
use crate::error::{Error, Result};
use crate::fit::{PageFit, page_geometry};
use crate::group;
use crate::pyjson;
use crate::safetensors::Checkpoint;

/// The first eight bytes of an archive.
pub const MAGIC: &[u8; 8] = b"WAEQ0001";
const ALIGN: u64 = 8;
const CHUNK: usize = 1 << 20;

/// How to encode. The defaults are the Python package's, and what its published
/// archives hold.
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Bits a coordinate holds, 1 to 8.
    pub bits: u32,
    /// Knots on a page's curve.
    pub knots: usize,
    /// Weights to a page.
    pub page_size: usize,
    /// How often each page's centroids are refined.
    pub lloyd_iters: usize,
    /// Threads that fit the pages of a tensor; 0 is every core.
    pub workers: usize,
    /// Token embeddings and the output head as float16 instead of fitted pages. The
    /// Python package's default is no, and its published archives fit them.
    pub keep_embeddings_fp16: bool,
}

impl Default for EncodeOptions {
    fn default() -> EncodeOptions {
        EncodeOptions {
            bits: 4,
            knots: 8,
            page_size: 512,
            lloyd_iters: 10,
            workers: 0,
            keep_embeddings_fp16: false,
        }
    }
}

impl EncodeOptions {
    fn threads(&self) -> usize {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        match self.workers {
            0 => cores,
            n => n.max(1),
        }
    }
}

/// What an encode wrote.
#[derive(Debug)]
pub struct EncodeReport {
    pub path: PathBuf,
    pub entries: usize,
    pub total_params: u64,
    pub payload_bytes: u64,
    pub archive_bytes: u64,
    pub sha256: String,
    pub elapsed: Duration,
}

/// One array of the payload, at the place the archive holds it.
struct ArrayPlan {
    name: String,
    offset: u64,
    length: u64,
    shape: Vec<u64>,
    dtype: &'static str,
}

/// One entry of the manifest, with its arrays placed.
struct EntryPlan {
    name: String,
    kind: &'static str,
    codec: &'static str,
    shape: Vec<u64>,
    orig_dtype: String,
    meta: Map<String, Value>,
    arrays: Vec<ArrayPlan>,
    member_names: Vec<String>,
}

/// The arrays of a page-coded tensor and the meta its blob carries, for `numel` elements.
fn page_arrays(
    prefix: &str,
    numel: usize,
    fit: &PageFit,
    page_size: usize,
) -> (Vec<ArraySpec>, Map<String, Value>) {
    let (page_len, pages, pad) = page_geometry(numel, page_size);
    let knots = if pages == 0 { 0 } else { fit.knots() };
    let specs = vec![
        ArraySpec {
            name: format!("{prefix}x_knots"),
            shape: vec![knots as u64],
            length: (4 * knots) as u64,
            dtype: "float32",
        },
        ArraySpec {
            name: format!("{prefix}y_knots"),
            shape: vec![pages as u64, knots as u64],
            length: (2 * pages * knots) as u64,
            dtype: "float16",
        },
        ArraySpec {
            name: format!("{prefix}packed_idx"),
            shape: vec![fit.packed_len(pages * page_len) as u64],
            length: fit.packed_len(pages * page_len) as u64,
            dtype: "uint8",
        },
    ];
    let mut meta = Map::new();
    meta.insert("bits".into(), json!(fit.bits()));
    meta.insert("num_knots".into(), json!(knots));
    meta.insert("page_size".into(), json!(page_len));
    meta.insert("num_pages".into(), json!(pages));
    meta.insert("pad".into(), json!(pad));
    (specs, meta)
}

/// An array before it is placed.
struct ArraySpec {
    name: String,
    shape: Vec<u64>,
    length: u64,
    dtype: &'static str,
}

/// Place the arrays of every entry one after the other, each aligned.
fn plan(checkpoint: &Checkpoint, fit: &PageFit, options: &EncodeOptions) -> Result<Vec<EntryPlan>> {
    let shapes: BTreeMap<String, Vec<u64>> = checkpoint
        .tensors
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor.shape.clone()))
        .collect();
    let group::Division {
        trajectories,
        standalone,
    } = group::group_layer_tensors(&shapes, 2);
    let mut entries = Vec::with_capacity(trajectories.len() + standalone.len());
    let mut cursor = 0u64;
    let place = |specs: Vec<ArraySpec>, cursor: &mut u64| -> Vec<ArrayPlan> {
        specs
            .into_iter()
            .map(|spec| {
                *cursor = align_up(*cursor);
                let offset = *cursor;
                *cursor += spec.length;
                ArrayPlan {
                    name: spec.name,
                    offset,
                    length: spec.length,
                    shape: spec.shape,
                    dtype: spec.dtype,
                }
            })
            .collect()
    };
    for (name, members) in trajectories {
        let first = &checkpoint.tensors[&members[0].1];
        let (layer_shape, stored) = (first.shape.clone(), first.stored);
        for (_, member) in &members[1..] {
            let tensor = &checkpoint.tensors[member];
            if tensor.shape != layer_shape || tensor.stored != stored {
                return Err(Error::Unsupported(format!(
                    "the layers of {name} differ in shape or type, which a trajectory needs to agree on"
                )));
            }
        }
        let num_layers = members.len() as u64;
        let coords: Vec<Value> = members
            .iter()
            .map(|(index, _)| Value::Number(serde_json::Number::from_f64(*index as f64).unwrap()))
            .collect();
        let mut meta = Map::new();
        meta.insert("num_layers".into(), json!(num_layers));
        meta.insert("layer_shape".into(), json!(layer_shape));
        meta.insert("x_spacing".into(), json!("uniform"));
        meta.insert("x_coords".into(), Value::Array(coords.clone()));
        meta.insert("x_min".into(), coords[0].clone());
        meta.insert("x_max".into(), coords[coords.len() - 1].clone());
        meta.insert("extrapolate".into(), json!("linear"));
        meta.insert(
            "layer_indices".into(),
            Value::Array(members.iter().map(|(index, _)| json!(index)).collect()),
        );
        meta.insert("trajectory_mode".into(), json!("spline"));
        meta.insert("num_knots".into(), json!(num_layers));
        meta.insert("num_basis".into(), json!(num_layers));
        meta.insert("x_knots".into(), Value::Array(coords));
        let numel: u64 = layer_shape.iter().product();
        let mut sub_metas = Vec::with_capacity(members.len());
        let mut keys = Vec::with_capacity(members.len());
        let mut arrays = Vec::with_capacity(3 * members.len());
        for k in 0..members.len() {
            let (specs, sub_meta) = page_arrays(
                &format!("basis_{k}."),
                numel as usize,
                fit,
                options.page_size,
            );
            sub_metas.push(Value::Object(sub_meta));
            keys.push(json!(["x_knots", "y_knots", "packed_idx"]));
            arrays.extend(place(specs, &mut cursor));
        }
        meta.insert("sub_codec".into(), json!("spline_quantile"));
        meta.insert("sub_metas".into(), Value::Array(sub_metas));
        meta.insert("sub_array_keys".into(), Value::Array(keys));
        let mut shape = vec![num_layers];
        shape.extend(layer_shape);
        entries.push(EntryPlan {
            name,
            kind: "trajectory",
            codec: "hybrid",
            shape,
            orig_dtype: stored.name().into(),
            meta,
            arrays,
            member_names: members.into_iter().map(|(_, member)| member).collect(),
        });
    }
    for name in standalone {
        let tensor = &checkpoint.tensors[&name];
        let numel = tensor.numel() as usize;
        // `_should_passthrough`: a one-dimensional tensor, and the embeddings only on request.
        let passthrough = tensor.shape.len() <= 1
            || (options.keep_embeddings_fp16 && group::is_embedding_or_head(&name));
        let (codec, meta, specs) = if passthrough {
            (
                "passthrough",
                Map::new(),
                vec![ArraySpec {
                    name: "weights".into(),
                    // A scalar is stored as one element, as numpy makes it contiguous.
                    shape: if tensor.shape.is_empty() {
                        vec![1]
                    } else {
                        tensor.shape.clone()
                    },
                    length: (2 * numel) as u64,
                    dtype: "float16",
                }],
            )
        } else {
            let (specs, meta) = page_arrays("", numel, fit, options.page_size);
            ("spline_quantile", meta, specs)
        };
        let arrays = place(specs, &mut cursor);
        entries.push(EntryPlan {
            name,
            kind: "tensor",
            codec,
            shape: tensor.shape.clone(),
            orig_dtype: tensor.stored.name().into(),
            meta,
            arrays,
            member_names: Vec::new(),
        });
    }
    Ok(entries)
}

fn align_up(offset: u64) -> u64 {
    offset.div_ceil(ALIGN) * ALIGN
}

/// The tokenizer and generation files of a checkpoint directory, as the archive bundles
/// them: in this order, each the base64 of its bytes.
fn tokenizer_files(dir: Option<&Path>) -> Result<Value> {
    let mut files = Map::new();
    if let Some(dir) = dir {
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "added_tokens.json",
            "chat_template.jinja",
            "generation_config.json",
        ] {
            let path = dir.join(name);
            if path.is_file() {
                files.insert(name.into(), Value::String(base64(&std::fs::read(&path)?)));
            }
        }
    }
    Ok(Value::Object(files))
}

/// `base64.b64encode`: the standard alphabet, padded.
fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        out.push(ALPHABET[(n >> 18 & 63) as usize] as char);
        out.push(ALPHABET[(n >> 12 & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6 & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn codec_config(options: &EncodeOptions) -> Value {
    let mut config = Map::new();
    let mut put = |key: &str, value: Value| {
        config.insert(key.into(), value);
    };
    put("codec", json!("hybrid"));
    put("bits", json!(options.bits));
    put("degree", json!(7));
    put("page_size", json!(options.page_size));
    put("num_knots", json!(options.knots));
    put("dct_keep_ratio", json!(0.25));
    put("dct_block_size", json!(16));
    put("dct_page_layout", json!("block_row"));
    put("dct_curve", json!("auto"));
    put("trajectory_ratio", json!(1.0));
    put("trajectory_mode", json!("spline"));
    put("hybrid_sub_codec", json!("spline_quantile"));
    put("x_spacing", json!("uniform"));
    put("extrapolate", json!("linear"));
    put("lloyd_iters", json!(options.lloyd_iters));
    put("keep_1d_fp16", json!(true));
    put("keep_embeddings_fp16", json!(options.keep_embeddings_fp16));
    put("compensate", json!("none"));
    put("gptq_blocksize", json!(128));
    put("gptq_damp", json!(0.01));
    put("gptq_act_order", json!(false));
    put("calibration", json!(""));
    put("calibration_samples", json!(8));
    put("calibration_length", json!(1024));
    put("calibration_seed", json!(0));
    put("calibration_layers_per_pass", json!(0));
    Value::Object(config)
}

fn build_manifest(
    checkpoint: &Checkpoint,
    options: &EncodeOptions,
    entries: &[EntryPlan],
    payload_bytes: u64,
) -> Result<Value> {
    let mut manifest = Map::new();
    manifest.insert("format_version".into(), json!("0.2.0"));
    manifest.insert("codec_config".into(), codec_config(options));
    manifest.insert("model_config".into(), checkpoint.model_config.clone());
    manifest.insert(
        "tokenizer_files".into(),
        tokenizer_files(checkpoint.dir.as_deref())?,
    );
    manifest.insert("tied_weights".into(), checkpoint.tied_weights.clone());
    let total_params: u64 = entries
        .iter()
        .map(|entry| entry.shape.iter().product::<u64>())
        .sum();
    manifest.insert("total_params".into(), json!(total_params));
    manifest.insert("source_fp16_bytes".into(), json!(total_params * 2));
    manifest.insert("payload_bytes".into(), json!(payload_bytes));
    // A placeholder of the hash's length, patched once the payload is written.
    manifest.insert("sha256".into(), json!("0".repeat(64)));
    manifest.insert("summary_metrics".into(), Value::Object(Map::new()));
    manifest.insert(
        "entries".into(),
        Value::Array(
            entries
                .iter()
                .map(|entry| {
                    let mut arrays = Map::new();
                    for array in &entry.arrays {
                        arrays.insert(
                            array.name.clone(),
                            json!({
                                "offset": array.offset,
                                "length": array.length,
                                "shape": array.shape,
                                "dtype": array.dtype,
                            }),
                        );
                    }
                    json!({
                        "name": entry.name,
                        "kind": entry.kind,
                        "codec": entry.codec,
                        "shape": entry.shape,
                        "orig_dtype": entry.orig_dtype,
                        "meta": Value::Object(entry.meta.clone()),
                        "arrays": arrays,
                        "member_names": entry.member_names,
                    })
                })
                .collect(),
        ),
    );
    Ok(Value::Object(manifest))
}

/// Encode `source` into `output`, telling `progress` after every entry.
pub fn encode(
    source: &Path,
    output: &Path,
    options: &EncodeOptions,
    mut progress: impl FnMut(usize, usize),
) -> Result<EncodeReport> {
    let started = Instant::now();
    let threads = options.threads();
    let checkpoint = Checkpoint::open(source)?;
    let fit = PageFit::new(options.bits, options.knots, options.lloyd_iters)?;
    let entries = plan(&checkpoint, &fit, options)?;
    let payload_bytes = entries
        .last()
        .and_then(|entry| entry.arrays.last())
        .map_or(0, |array| array.offset + array.length);
    let manifest = build_manifest(&checkpoint, options, &entries, payload_bytes)?;
    let text = pyjson::dumps(&manifest);
    let hash_at = pyjson::value_offset(&manifest, "sha256")
        .ok_or_else(|| Error::Format("the manifest lost its hash".into()))?;
    let header = (MAGIC.len() + 8 + text.len()) as u64;
    let payload_start = align_up(header);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = File::create(output)?;
    file.write_all(MAGIC)?;
    file.write_all(&(text.len() as u64).to_le_bytes())?;
    file.write_all(text.as_bytes())?;
    file.write_all(&vec![0u8; (payload_start - header) as usize])?;

    let mut writer = Payload {
        file: &mut file,
        start: payload_start,
        cursor: 0,
        hash: Sha256::new(),
    };
    let total = entries.len();
    for (done, entry) in entries.iter().enumerate() {
        write_entry(&mut writer, &checkpoint, &fit, options, entry, threads)?;
        progress(done + 1, total);
    }
    let hash = writer.hash;
    let sha256 = hex(&hash.finalize());
    file.write_all_at(sha256.as_bytes(), (MAGIC.len() + 8) as u64 + hash_at as u64)?;
    file.set_len(payload_start + payload_bytes)?;
    file.sync_all().ok();
    Ok(EncodeReport {
        path: output.to_path_buf(),
        entries: entries.len(),
        total_params: entries
            .iter()
            .map(|entry| entry.shape.iter().product::<u64>())
            .sum(),
        payload_bytes,
        archive_bytes: payload_start + payload_bytes,
        sha256,
        elapsed: started.elapsed(),
    })
}

/// Where the payload goes, hashed as it is written.
struct Payload<'a> {
    file: &'a mut File,
    start: u64,
    cursor: u64,
    hash: Sha256,
}

impl Payload<'_> {
    /// Write one array at its offset, and the padding before it.
    fn array(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        let padding = (offset - self.cursor) as usize;
        if padding > 0 {
            let zeros = vec![0u8; padding];
            self.file.write_all_at(&zeros, self.start + self.cursor)?;
            self.hash.update(&zeros);
        }
        self.file.write_all_at(bytes, self.start + offset)?;
        self.hash.update(bytes);
        self.cursor = offset + bytes.len() as u64;
        Ok(())
    }

    /// Write an array too large to hold, a chunk at a time; `chunks` is given an `emit`
    /// for each piece, in order.
    fn chunked(
        &mut self,
        offset: u64,
        mut chunks: impl FnMut(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        if offset > self.cursor {
            // Only the padding before the array.
            self.array(offset, &[])?;
        }
        let mut written = 0u64;
        let start = self.start;
        let file = &mut *self.file;
        let hash = &mut self.hash;
        chunks(&mut |bytes: &[u8]| -> Result<()> {
            file.write_all_at(bytes, start + offset + written)?;
            hash.update(bytes);
            written += bytes.len() as u64;
            Ok(())
        })?;
        self.cursor = offset + written;
        Ok(())
    }
}

fn write_entry(
    writer: &mut Payload,
    checkpoint: &Checkpoint,
    fit: &PageFit,
    options: &EncodeOptions,
    entry: &EntryPlan,
    threads: usize,
) -> Result<()> {
    match entry.kind {
        "trajectory" => {
            for (k, member) in entry.member_names.iter().enumerate() {
                let tensor = &checkpoint.tensors[member];
                let bytes = checkpoint.read(member)?;
                let (page_len, _, _) = page_geometry(tensor.numel() as usize, options.page_size);
                let fitted = fit.fit_stored(
                    &bytes,
                    tensor.stored,
                    tensor.numel() as usize,
                    page_len,
                    threads,
                );
                let arrays = &entry.arrays[3 * k..3 * k + 3];
                writer.array(arrays[0].offset, &f32_bytes(fit.x_knots()))?;
                writer.array(arrays[1].offset, &u16_bytes(&fitted.y_knots))?;
                writer.array(arrays[2].offset, &fitted.packed)?;
            }
        }
        _ if entry.codec == "spline_quantile" => {
            let tensor = &checkpoint.tensors[&entry.name];
            let bytes = checkpoint.read(&entry.name)?;
            let (page_len, _, _) = page_geometry(tensor.numel() as usize, options.page_size);
            let fitted = fit.fit_stored(
                &bytes,
                tensor.stored,
                tensor.numel() as usize,
                page_len,
                threads,
            );
            writer.array(entry.arrays[0].offset, &f32_bytes(fit.x_knots()))?;
            writer.array(entry.arrays[1].offset, &u16_bytes(&fitted.y_knots))?;
            writer.array(entry.arrays[2].offset, &fitted.packed)?;
        }
        _ => {
            // Passed through as float16, a chunk at a time: an embedding is large.
            let tensor = &checkpoint.tensors[&entry.name];
            let bytes = checkpoint.read(&entry.name)?;
            let (stored, numel, size) =
                (tensor.stored, tensor.numel() as usize, tensor.stored.size());
            let offset = entry.arrays[0].offset;
            writer.chunked(offset, |emit| {
                let mut values = vec![0f32; CHUNK.min(numel)];
                let mut out = vec![0u8; 2 * values.len()];
                let mut at = 0;
                while at < numel {
                    let count = values.len().min(numel - at);
                    stored.to_f32(&bytes[at * size..(at + count) * size], &mut values[..count]);
                    for (slot, value) in out.as_chunks_mut::<2>().0.iter_mut().zip(&values[..count])
                    {
                        slot.copy_from_slice(&F16::from_f32(*value).0.to_le_bytes());
                    }
                    emit(&out[..2 * count])?;
                    at += count;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}
