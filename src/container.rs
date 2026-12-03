//! The `.waeq` container: magic, a JSON manifest, then the aligned array payloads.
//!
//! Binary layout (little-endian):
//! - `[0..8]` the magic `WAEQ0001`
//! - `[8..16]` a uint64: the byte length `M` of the manifest
//! - `[16..16+M]` the manifest as UTF-8 JSON
//! - zero padding to an 8-byte boundary, then the payloads; every array's offset in
//!   the manifest counts from the first payload byte
//!
//! Arrays are read with positional reads, so one [Archive] can be shared by any number
//! of threads and only the arrays a decoder asks for are ever read.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::dtype::Dtype;
use crate::error::{Error, Result};

pub const MAGIC: &[u8; 8] = b"WAEQ0001";
/// Format version this reader was written against (the one the Python package writes).
pub const FORMAT_VERSION: &str = "0.2.0";
const ALIGN: u64 = 8;
const VERIFY_CHUNK: usize = 4 * 1024 * 1024;

fn align_up(offset: u64) -> u64 {
    offset.div_ceil(ALIGN) * ALIGN
}

/// One array of the payload: where it starts, how long it is, and how it is shaped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrayInfo {
    pub offset: u64,
    pub length: u64,
    pub shape: Vec<u64>,
    pub dtype: String,
}

impl ArrayInfo {
    /// Number of elements the shape describes (one for a scalar).
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn dtype(&self) -> Result<Dtype> {
        Dtype::parse(&self.dtype)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    Tensor,
    Trajectory,
}

/// One entry of the manifest: a tensor stored on its own, or a trajectory group whose
/// members share a cross-layer equation.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub kind: EntryKind,
    pub codec: String,
    pub shape: Vec<u64>,
    pub orig_dtype: String,
    pub meta: Value,
    pub arrays: BTreeMap<String, ArrayInfo>,
    pub member_names: Vec<String>,
}

impl Entry {
    pub fn is_trajectory(&self) -> bool {
        self.kind == EntryKind::Trajectory
    }

    /// Elements of the stored shape: a trajectory's shape already counts every member.
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn payload_bytes(&self) -> u64 {
        self.arrays.values().map(|a| a.length).sum()
    }

    pub fn array(&self, name: &str) -> Result<&ArrayInfo> {
        self.arrays
            .get(name)
            .ok_or_else(|| Error::Format(format!("entry {:?} has no array {name:?}", self.name)))
    }

    pub fn meta_u64(&self, key: &str) -> Result<u64> {
        meta_u64(&self.meta, key, &self.name)
    }

    pub fn meta_f64(&self, key: &str) -> Result<f64> {
        meta_f64(&self.meta, key, &self.name)
    }

    pub fn meta_str(&self, key: &str) -> Result<&str> {
        meta_str(&self.meta, key, &self.name)
    }

    pub fn meta_f64_list(&self, key: &str) -> Result<Vec<f64>> {
        meta_f64_list(&self.meta, key, &self.name)
    }
}

/// Typed reads of the free-form `meta` object of an entry.
pub fn meta_u64(meta: &Value, key: &str, entry: &str) -> Result<u64> {
    meta.get(key).and_then(Value::as_u64).ok_or_else(|| {
        Error::Format(format!(
            "entry {entry:?} lacks the integer meta field {key:?}"
        ))
    })
}

pub fn meta_f64(meta: &Value, key: &str, entry: &str) -> Result<f64> {
    meta.get(key).and_then(Value::as_f64).ok_or_else(|| {
        Error::Format(format!(
            "entry {entry:?} lacks the number meta field {key:?}"
        ))
    })
}

pub fn meta_str<'a>(meta: &'a Value, key: &str, entry: &str) -> Result<&'a str> {
    meta.get(key).and_then(Value::as_str).ok_or_else(|| {
        Error::Format(format!(
            "entry {entry:?} lacks the string meta field {key:?}"
        ))
    })
}

pub fn meta_f64_list(meta: &Value, key: &str, entry: &str) -> Result<Vec<f64>> {
    meta.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Format(format!("entry {entry:?} lacks the list meta field {key:?}")))?
        .iter()
        .map(|v| {
            v.as_f64().ok_or_else(|| {
                Error::Format(format!(
                    "entry {entry:?} has a non-number in its meta field {key:?}"
                ))
            })
        })
        .collect()
}

/// The whole manifest: the archive's configuration, and one entry per stored tensor or group.
#[derive(Clone, Debug)]
pub struct Manifest {
    pub format_version: String,
    pub codec_config: Value,
    pub model_config: Value,
    pub tokenizer_files: BTreeMap<String, String>,
    pub tied_weights: BTreeMap<String, String>,
    pub entries: Vec<Entry>,
    pub total_params: u64,
    pub source_fp16_bytes: u64,
    pub payload_bytes: u64,
    pub sha256: String,
    pub summary_metrics: Value,
}

impl Manifest {
    /// Every stored tensor: the standalone entries and the members of each trajectory.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().flat_map(|e| {
            if e.is_trajectory() {
                e.member_names
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .into_iter()
            } else {
                vec![e.name.as_str()].into_iter()
            }
        })
    }

    /// FP16 bytes of the source divided by the bytes the equations take.
    pub fn compression_ratio(&self) -> f64 {
        self.source_fp16_bytes as f64 / self.payload_bytes.max(1) as f64
    }

    pub fn bits_per_param(&self) -> f64 {
        (self.payload_bytes * 8) as f64 / self.total_params.max(1) as f64
    }
}

#[derive(Deserialize)]
struct RawManifest {
    format_version: String,
    codec_config: Value,
    model_config: Value,
    #[serde(default)]
    tokenizer_files: BTreeMap<String, String>,
    #[serde(default)]
    tied_weights: BTreeMap<String, String>,
    entries: Vec<RawEntry>,
    total_params: u64,
    source_fp16_bytes: u64,
    payload_bytes: u64,
    sha256: String,
    #[serde(default)]
    summary_metrics: Value,
}

#[derive(Deserialize)]
struct RawEntry {
    name: String,
    kind: String,
    codec: String,
    shape: Vec<u64>,
    orig_dtype: String,
    #[serde(default)]
    meta: Value,
    arrays: BTreeMap<String, RawArray>,
    #[serde(default)]
    member_names: Vec<String>,
}

#[derive(Deserialize)]
struct RawArray {
    offset: u64,
    length: u64,
    shape: Vec<u64>,
    dtype: String,
}

/// An open archive: its parsed manifest and the file the arrays are read from.
pub struct Archive {
    path: PathBuf,
    file: File,
    file_len: u64,
    payload_start: u64,
    manifest: Manifest,
    by_name: HashMap<String, usize>,
    by_member: HashMap<String, (usize, usize)>,
}

impl Archive {
    /// Open the archive and parse its manifest; nothing of the payload is read.
    pub fn open(path: impl AsRef<Path>) -> Result<Archive> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        let shown = path.display();
        if file_len < 16 {
            return Err(Error::Format(format!(
                "{shown} is {file_len} bytes, shorter than a header"
            )));
        }
        let mut header = [0u8; 16];
        file.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(Error::Format(format!(
                "{shown} lacks the WAEQ0001 magic header"
            )));
        }
        let manifest_len = u64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
        if manifest_len > file_len - 16 {
            return Err(Error::Format(format!("{shown} ends inside its manifest")));
        }
        let mut bytes = vec![0u8; manifest_len as usize];
        file.read_exact(&mut bytes)?;
        let raw: RawManifest =
            serde_json::from_slice(&bytes).map_err(|e| Error::Format(format!("{shown}: {e}")))?;
        let manifest = build_manifest(raw, &shown.to_string())?;
        let payload_start = align_up(16 + manifest_len);
        if payload_start.saturating_add(manifest.payload_bytes) > file_len {
            return Err(Error::Format(format!(
                "{shown} ends inside its payload: the manifest wants {} bytes",
                manifest.payload_bytes
            )));
        }

        let mut by_name = HashMap::with_capacity(manifest.entries.len());
        let mut by_member = HashMap::new();
        for (index, entry) in manifest.entries.iter().enumerate() {
            by_name.insert(entry.name.clone(), index);
            if entry.is_trajectory() {
                for (member, name) in entry.member_names.iter().enumerate() {
                    by_member.insert(name.clone(), (index, member));
                }
            }
        }
        Ok(Archive {
            path,
            file,
            file_len,
            payload_start,
            manifest,
            by_name,
            by_member,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Offset of the first payload byte in the file.
    pub fn payload_start(&self) -> u64 {
        self.payload_start
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.by_name
            .get(name)
            .map(|&i| &self.manifest.entries[i])
            .ok_or_else(|| Error::NotFound(name.to_string()))
    }

    /// Resolve a tensor name to its entry: a standalone tensor, or a member of a
    /// trajectory with its index in the group.
    pub fn lookup(&self, tensor_name: &str) -> Result<(&Entry, Option<usize>)> {
        if let Some(&i) = self.by_name.get(tensor_name) {
            return Ok((&self.manifest.entries[i], None));
        }
        if let Some(&(i, member)) = self.by_member.get(tensor_name) {
            return Ok((&self.manifest.entries[i], Some(member)));
        }
        Err(Error::NotFound(tensor_name.to_string()))
    }

    /// Read a whole array.
    pub fn read_array(&self, array: &ArrayInfo) -> Result<Vec<u8>> {
        let mut buffer = vec![0u8; array.length as usize];
        self.read_slice(array, 0, &mut buffer)?;
        Ok(buffer)
    }

    /// Read `buffer.len()` bytes of an array, starting `skip` bytes into it.
    pub fn read_slice(&self, array: &ArrayInfo, skip: u64, buffer: &mut [u8]) -> Result<()> {
        let length = buffer.len() as u64;
        if skip
            .checked_add(length)
            .is_none_or(|end| end > array.length)
        {
            return Err(Error::Format(format!(
                "a read of bytes {skip}..{} reaches past the {} bytes of an array",
                skip + length,
                array.length
            )));
        }
        read_at(&self.file, buffer, self.payload_start + array.offset + skip)?;
        Ok(())
    }

    /// Recompute the payload's SHA-256 and compare it with the manifest's.
    pub fn verify(&self) -> Result<bool> {
        let mut hasher = Sha256::new();
        let first = VERIFY_CHUNK.min(self.manifest.payload_bytes as usize);
        let mut buffer = vec![0u8; first];
        let mut offset = self.payload_start;
        let mut remaining = self.manifest.payload_bytes;
        while remaining > 0 {
            let take = remaining.min(VERIFY_CHUNK as u64) as usize;
            read_at(&self.file, &mut buffer[..take], offset)?;
            hasher.update(&buffer[..take]);
            offset += take as u64;
            remaining -= take as u64;
        }
        let digest: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Ok(digest.eq_ignore_ascii_case(&self.manifest.sha256))
    }
}

impl std::fmt::Debug for Archive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Archive")
            .field("path", &self.path)
            .field("entries", &self.manifest.entries.len())
            .field("payload_bytes", &self.manifest.payload_bytes)
            .finish()
    }
}

/// A positional read: it leaves the file offset alone, so threads share one open file.
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buffer, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        clone.read_exact(buffer)
    }
}

fn build_manifest(raw: RawManifest, shown: &str) -> Result<Manifest> {
    let mut entries = Vec::with_capacity(raw.entries.len());
    for e in raw.entries {
        let mut arrays = BTreeMap::new();
        for (name, a) in e.arrays {
            let dtype =
                Dtype::parse(&a.dtype).map_err(|d| Error::Format(format!("{shown}: {d}")))?;
            if a.offset
                .checked_add(a.length)
                .is_none_or(|end| end > raw.payload_bytes)
            {
                return Err(Error::Format(format!(
                    "{shown}: array {name:?} of entry {:?} lies outside the payload",
                    e.name
                )));
            }
            let expected: u64 = a.shape.iter().product::<u64>() * dtype.size() as u64;
            if a.length != expected {
                return Err(Error::Format(format!(
                    "{shown}: array {name:?} of entry {:?} is {} bytes for a {:?} {:?}",
                    e.name, a.length, a.shape, a.dtype
                )));
            }
            arrays.insert(
                name,
                ArrayInfo {
                    offset: a.offset,
                    length: a.length,
                    shape: a.shape,
                    dtype: a.dtype,
                },
            );
        }
        let meta = match e.meta {
            Value::Object(_) => e.meta,
            Value::Null => Value::Object(Default::default()),
            _ => {
                return Err(Error::Format(format!(
                    "{shown}: entry {:?} has a meta that is not an object",
                    e.name
                )));
            }
        };
        let kind = if e.kind == "trajectory" {
            EntryKind::Trajectory
        } else {
            EntryKind::Tensor
        };
        if kind == EntryKind::Trajectory && e.member_names.is_empty() {
            return Err(Error::Format(format!(
                "{shown}: trajectory {:?} lists no members",
                e.name
            )));
        }
        entries.push(Entry {
            name: e.name,
            kind,
            codec: e.codec,
            shape: e.shape,
            orig_dtype: e.orig_dtype,
            meta,
            arrays,
            member_names: e.member_names,
        });
    }
    Ok(Manifest {
        format_version: raw.format_version,
        codec_config: raw.codec_config,
        model_config: raw.model_config,
        tokenizer_files: raw.tokenizer_files,
        tied_weights: raw.tied_weights,
        entries,
        total_params: raw.total_params,
        source_fp16_bytes: raw.source_fp16_bytes,
        payload_bytes: raw.payload_bytes,
        sha256: raw.sha256,
        summary_metrics: raw.summary_metrics,
    })
}
