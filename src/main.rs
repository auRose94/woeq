//! The `woeq` command line: encode checkpoints, inspect, verify, decode and benchmark `.waeq` archives.

use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use clap::{Parser, Subcommand};
use serde_json::{Value, json};

use woeq::container::{Archive, Entry};
use woeq::decode::{DecodeOptions, decode_named};
use woeq::dtype::OutDtype;
use woeq::encode::{EncodeOptions, encode};
use woeq::{Error, Result};

/// Exit status of a failed verification, as in the Python `waeq` command.
const CORRUPT: i32 = 2;
const GIB: u64 = 1 << 30;

#[derive(Parser)]
#[command(
    name = "woeq",
    version,
    about = "WoEQ, weights over equations: reads .waeq archives and synthesizes their tensors"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show what an archive holds; --verify recomputes the payload hash
    Inspect {
        file: PathBuf,
        /// Recompute the payload's SHA-256 and compare it with the manifest
        #[arg(long)]
        verify: bool,
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
    },
    /// List the stored tensor names
    Names {
        file: PathBuf,
        /// Only names containing this text
        #[arg(long)]
        filter: Option<String>,
        /// Names to print
        #[arg(long, default_value_t = 40)]
        limit: usize,
    },
    /// Decode one tensor: write its elements to a file, or print their SHA-256
    Decode {
        file: PathBuf,
        /// A stored tensor, or a member of a trajectory
        name: String,
        /// Output dtype: bfloat16, float16, float32 or float64 (short: bf16, f16, f32, f64)
        #[arg(long)]
        dtype: Option<String>,
        /// Depth to evaluate a trajectory member at, instead of its own
        #[arg(long)]
        x: Option<f64>,
        /// Write the elements here as raw little-endian bytes
        #[arg(long)]
        out: Option<PathBuf>,
        /// Threads decoding the pages of the tensor
        #[arg(long, default_value_t = 1)]
        workers: usize,
    },
    /// Decode every tensor of the archive and report how long it took
    Bench {
        file: PathBuf,
        /// Output dtype (see decode); defaults to what the archive was encoded from
        #[arg(long)]
        dtype: Option<String>,
        /// Threads, each decoding one tensor at a time
        #[arg(long, default_value_t = 1)]
        workers: usize,
        /// Decode at most this many tensors, spread over the archive
        #[arg(long)]
        limit: Option<usize>,
        /// Print the SHA-256 of every decoded tensor, sorted by name
        #[arg(long)]
        hashes: bool,
        /// Decode only the tensors named in this file, one per line
        #[arg(long)]
        names: Option<PathBuf>,
    },
    /// Encode a Hugging Face SafeTensors checkpoint into a .waeq archive, with the same
    /// bytes the Python package's `hybrid` codec writes
    Encode {
        /// A checkpoint directory or a single .safetensors file
        source: PathBuf,
        /// The archive to write
        output: PathBuf,
        /// Bits a coordinate holds
        #[arg(long, default_value_t = 4)]
        bits: u32,
        /// Knots on each page's curve
        #[arg(long, default_value_t = 8)]
        knots: usize,
        /// Weights to a page
        #[arg(long, default_value_t = 512)]
        page_size: usize,
        /// How often each page's centroids are refined
        #[arg(long, default_value_t = 10)]
        lloyd_iters: usize,
        /// Threads that fit the pages of a tensor (0: every core)
        #[arg(long, default_value_t = 0)]
        workers: usize,
        /// Token embeddings and the output head as float16 instead of fitted pages
        #[arg(long)]
        embeddings_fp16: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.command {
        Command::Inspect { file, verify, json } => inspect(&file, verify, json),
        Command::Names {
            file,
            filter,
            limit,
        } => names(&file, filter.as_deref(), limit),
        Command::Decode {
            file,
            name,
            dtype,
            x,
            out,
            workers,
        } => decode(&file, &name, dtype.as_deref(), x, out.as_ref(), workers),
        Command::Bench {
            file,
            dtype,
            workers,
            limit,
            hashes,
            names,
        } => bench(
            &file,
            dtype.as_deref(),
            workers,
            limit,
            hashes,
            names.as_ref(),
        ),
        Command::Encode {
            source,
            output,
            bits,
            knots,
            page_size,
            lloyd_iters,
            workers,
            embeddings_fp16,
        } => encode_command(
            &source,
            &output,
            &EncodeOptions {
                bits,
                knots,
                page_size,
                lloyd_iters,
                workers,
                keep_embeddings_fp16: embeddings_fp16,
            },
        ),
    };
    std::process::exit(code);
}

/// `encode`: the pipeline, with a line of progress for every fiftieth of the entries.
fn encode_command(
    source: &std::path::Path,
    output: &std::path::Path,
    options: &EncodeOptions,
) -> i32 {
    let started = Instant::now();
    let mut shown = 0usize;
    let report = match encode(source, output, options, |done, total| {
        let part = 50 * done / total.max(1);
        if part > shown || done == total {
            shown = part;
            eprintln!(
                "[encode] {done}/{total} entries, {:.1} s",
                started.elapsed().as_secs_f64()
            );
        }
    }) {
        Ok(report) => report,
        Err(e) => return fail(e),
    };
    let source_fp16 = report.total_params * 2;
    println!(
        "woeq: {} entries, {} parameters in {} ({:.2}x against bf16, {:.2} bits a parameter) in {:.1} s",
        report.entries,
        report.total_params,
        human(report.archive_bytes),
        source_fp16 as f64 / report.archive_bytes.max(1) as f64,
        8.0 * report.payload_bytes as f64 / report.total_params.max(1) as f64,
        report.elapsed.as_secs_f64()
    );
    println!("woeq: payload SHA-256 {}", report.sha256);
    0
}

fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

/// A size in the largest unit below 1024 of its kind.
fn human(bytes: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    if bytes < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else if bytes < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else {
        gib(bytes)
    }
}

fn json_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items.iter().map(json_str).collect::<Vec<_>>().join(", "),
        Value::Null => "-".to_string(),
        other => other.to_string(),
    }
}

fn inspect(path: &PathBuf, verify: bool, json: bool) -> i32 {
    let archive = match Archive::open(path) {
        Ok(archive) => archive,
        Err(e) => return fail(e),
    };
    let manifest = archive.manifest();
    let verified = if verify {
        match archive.verify() {
            Ok(ok) => Some(ok),
            Err(e) => return fail(e),
        }
    } else {
        None
    };
    if verified == Some(false) && !json {
        eprintln!(
            "woeq: the payload of {} does not match its manifest",
            archive.path().display()
        );
    }

    let mut trajectories = 0usize;
    let mut members = 0usize;
    let mut tensors = 0usize;
    let mut codecs: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in &manifest.entries {
        if entry.is_trajectory() {
            trajectories += 1;
            members += entry.member_names.len();
        } else {
            tensors += 1;
        }
        *codecs.entry(entry.codec.as_str()).or_default() += 1;
    }
    let config = &manifest.codec_config;
    let field = |key: &str| config.get(key).cloned().unwrap_or(Value::Null);
    let report = json!({
        "path": archive.path().display().to_string(),
        "format_version": manifest.format_version,
        "model_type": manifest.model_config.get("model_type"),
        "architectures": manifest.model_config.get("architectures"),
        "codec_config": manifest.codec_config,
        "total_params": manifest.total_params,
        "source_fp16_bytes": manifest.source_fp16_bytes,
        "payload_bytes": manifest.payload_bytes,
        "compression_ratio": (manifest.compression_ratio() * 10_000.0).round() / 10_000.0,
        "bits_per_param": (manifest.bits_per_param() * 10_000.0).round() / 10_000.0,
        "trajectories": trajectories,
        "trajectory_members": members,
        "standalone_tensors": tensors,
        "codecs": codecs,
        "tied_weights": manifest.tied_weights,
        "tokenizer_files": manifest.tokenizer_files.keys().collect::<Vec<_>>(),
        "sha256": manifest.sha256,
        "checksum_verified": verified,
        "summary_metrics": manifest.summary_metrics,
    });
    if json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        let codecs = codecs
            .iter()
            .map(|(name, n)| format!("{name} {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "WAEQ archive: {} (format {})",
            archive.path().display(),
            manifest.format_version
        );
        println!(
            "  Model:        {} ({})",
            json_str(
                manifest
                    .model_config
                    .get("model_type")
                    .unwrap_or(&Value::Null)
            ),
            json_str(
                manifest
                    .model_config
                    .get("architectures")
                    .unwrap_or(&Value::Null)
            )
        );
        println!(
            "  Codec:        {}/{}, {} bits, {} knots per {}-weight page, {} trajectory x{}",
            field("codec").as_str().unwrap_or("?"),
            field("hybrid_sub_codec").as_str().unwrap_or("-"),
            field("bits"),
            field("num_knots"),
            field("page_size"),
            field("trajectory_mode").as_str().unwrap_or("-"),
            field("trajectory_ratio")
        );
        println!("  Params:       {}", manifest.total_params);
        println!(
            "  Payload:      {} of equations for {} of fp16: {:.2}x, {:.2} bits/param",
            human(manifest.payload_bytes),
            human(manifest.source_fp16_bytes),
            manifest.compression_ratio(),
            manifest.bits_per_param()
        );
        println!(
            "  Entries:      {trajectories} trajectories ({members} members), {tensors} tensors"
        );
        println!("  Codecs:       {codecs}");
        println!(
            "  Tokenizer:    {}",
            manifest
                .tokenizer_files
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        );
        let state = match verified {
            Some(true) => "VALID",
            Some(false) => "CORRUPTED",
            None => "not checked",
        };
        println!(
            "  SHA-256:      {state} ({}...)",
            &manifest.sha256[..manifest.sha256.len().min(16)]
        );
    }
    if verified == Some(false) { CORRUPT } else { 0 }
}

fn names(path: &PathBuf, filter: Option<&str>, limit: usize) -> i32 {
    let archive = match Archive::open(path) {
        Ok(archive) => archive,
        Err(e) => return fail(e),
    };
    let mut shown = 0usize;
    let mut hidden = 0usize;
    for name in archive.manifest().tensor_names() {
        if filter.is_some_and(|text| !name.contains(text)) {
            continue;
        }
        if shown == limit {
            hidden += 1;
        } else {
            let (entry, member) = archive.lookup(name).unwrap();
            let shape = match member {
                Some(_) => entry
                    .meta
                    .get("layer_shape")
                    .cloned()
                    .unwrap_or(Value::Null),
                None => json!(entry.shape),
            };
            println!("{name}\t{}", serde_json::to_string(&shape).unwrap());
            shown += 1;
        }
    }
    if hidden > 0 {
        println!("... and {hidden} more (raise --limit to list them)");
    }
    0
}

fn output_dtype(requested: Option<&str>, entry: Option<&Entry>) -> Result<OutDtype> {
    match requested {
        Some(name) => OutDtype::parse(name),
        None => entry.map_or(Ok(OutDtype::BFloat16), |e| OutDtype::parse(&e.orig_dtype)),
    }
}

fn decode(
    path: &PathBuf,
    name: &str,
    dtype: Option<&str>,
    x: Option<f64>,
    out: Option<&PathBuf>,
    workers: usize,
) -> i32 {
    let archive = match Archive::open(path) {
        Ok(archive) => archive,
        Err(e) => return fail(e),
    };
    let dtype = match output_dtype(dtype, archive.lookup(name).ok().map(|(e, _)| e)) {
        Ok(dtype) => dtype,
        Err(e) => return fail(e),
    };
    let options = DecodeOptions::new(dtype).with_workers(workers);
    let started = Instant::now();
    let tensor = match x {
        Some(x) => {
            let (entry, member) = match archive.lookup(name) {
                Ok(found) => found,
                Err(e) => return fail(e),
            };
            woeq::decode::decode_member(&archive, entry, member.unwrap_or(0), Some(x), &options)
        }
        None => decode_named(&archive, name, &options),
    };
    let tensor = match tensor {
        Ok(tensor) => tensor,
        Err(e) => return fail(e),
    };
    let seconds = started.elapsed().as_secs_f64();
    if let Some(out) = out {
        if let Err(e) = std::fs::write(out, &tensor.data) {
            return fail(e.into());
        }
        eprintln!(
            "woeq: {} {:?} as {} ({} bytes) written to {} in {:.3}s",
            name,
            tensor.shape,
            tensor.dtype.name(),
            tensor.data.len(),
            out.display(),
            seconds
        );
    } else {
        println!(
            "{}  {:?} {} {} {:.3}s",
            tensor.sha256(),
            tensor.shape,
            tensor.dtype.name(),
            tensor.numel(),
            seconds
        );
    }
    0
}

/// One tensor to decode in a benchmark: a standalone entry, or a member of a trajectory.
#[derive(Clone)]
struct Piece {
    entry: usize,
    member: Option<usize>,
    name: String,
    numel: u64,
}

fn bench(
    path: &PathBuf,
    dtype: Option<&str>,
    workers: usize,
    limit: Option<usize>,
    hashes: bool,
    names: Option<&PathBuf>,
) -> i32 {
    let opened = Instant::now();
    let archive = match Archive::open(path) {
        Ok(archive) => archive,
        Err(e) => return fail(e),
    };
    let manifest = archive.manifest();
    let default_dtype = manifest
        .entries
        .first()
        .map_or(Ok(OutDtype::BFloat16), |e| OutDtype::parse(&e.orig_dtype));
    let dtype = match dtype {
        Some(name) => match OutDtype::parse(name) {
            Ok(dtype) => dtype,
            Err(e) => return fail(e),
        },
        None => match default_dtype {
            Ok(dtype) => dtype,
            Err(e) => return fail(e),
        },
    };
    let mut pieces: Vec<Piece> = Vec::new();
    for (index, entry) in manifest.entries.iter().enumerate() {
        if entry.is_trajectory() {
            let per_member = entry.numel() / entry.member_names.len().max(1) as u64;
            for (member, name) in entry.member_names.iter().enumerate() {
                pieces.push(Piece {
                    entry: index,
                    member: Some(member),
                    name: name.clone(),
                    numel: per_member,
                });
            }
        } else {
            pieces.push(Piece {
                entry: index,
                member: None,
                name: entry.name.clone(),
                numel: entry.numel(),
            });
        }
    }
    if let Some(names) = names {
        // Only the tensors the file lists; the Python reference hashes name them the same way.
        let listed = match std::fs::read_to_string(names) {
            Ok(text) => text,
            Err(e) => return fail(e.into()),
        };
        let mut kept = Vec::new();
        for name in listed
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            match pieces.iter().find(|piece| piece.name == name) {
                Some(piece) => kept.push(piece.clone()),
                None => return fail(Error::NotFound(name.to_string())),
            }
        }
        pieces = kept;
    } else if let Some(limit) = limit {
        // A sample spread over the archive rather than its first tensors.
        let step = pieces.len().div_ceil(limit).max(1);
        pieces = pieces.into_iter().step_by(step).take(limit).collect();
    }
    // The largest first, so the threads finish together.
    pieces.sort_by_key(|piece| std::cmp::Reverse(piece.numel));
    let total: u64 = pieces.iter().map(|p| p.numel).sum();
    let expected_bytes = (total as usize * dtype.size()) as u64;
    eprintln!(
        "woeq: {} tensors, {} elements as {} on {workers} thread(s); manifest read in {:.3}s",
        pieces.len(),
        total,
        dtype.name(),
        opened.elapsed().as_secs_f64()
    );

    let queue = Mutex::new(pieces.into_iter().collect::<VecDeque<_>>());
    let done = AtomicUsize::new(0);
    let bytes = AtomicU64::new(0);
    let digests = Mutex::new(Vec::new());
    let failures = Mutex::new(Vec::new());
    let started = Instant::now();
    let (archive, entries) = (&archive, &manifest.entries);
    thread::scope(|scope| {
        for _ in 0..workers.max(1) {
            let (queue, done, bytes, digests, failures) =
                (&queue, &done, &bytes, &digests, &failures);
            scope.spawn(move || {
                loop {
                    let piece = match queue.lock() {
                        Ok(mut queue) => queue.pop_front(),
                        Err(_) => None,
                    };
                    let Some(piece) = piece else { break };
                    let options = DecodeOptions::new(dtype);
                    let decoded = match piece.member {
                        Some(member) => woeq::decode::decode_member(
                            archive,
                            &entries[piece.entry],
                            member,
                            None,
                            &options,
                        ),
                        None => {
                            woeq::decode::decode_entry(archive, &entries[piece.entry], &options)
                        }
                    };
                    match decoded {
                        Ok(tensor) => {
                            bytes.fetch_add(tensor.data.len() as u64, Ordering::Relaxed);
                            if hashes {
                                digests.lock().unwrap().push((piece.name, tensor.sha256()));
                            }
                        }
                        Err(e) => failures
                            .lock()
                            .unwrap()
                            .push(format!("{}: {e}", piece.name)),
                    }
                    let count = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if count % 2000 == 0 {
                        eprintln!(
                            "woeq: {count} tensors, {:.1}s",
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    let seconds = started.elapsed().as_secs_f64();
    let produced = bytes.load(Ordering::Relaxed);
    if hashes {
        let mut digests = digests.into_inner().unwrap();
        digests.sort();
        let mut out = std::io::stdout().lock();
        for (name, digest) in &digests {
            let _ = writeln!(out, "{digest}  {name}");
        }
    }
    eprintln!(
        "woeq: {} tensors, {} as {} in {:.3}s ({:.1} MiB/s, {:.2} G elements/s)",
        done.load(Ordering::Relaxed),
        gib(produced),
        dtype.name(),
        seconds,
        produced as f64 / (1u64 << 20) as f64 / seconds.max(1e-9),
        total as f64 / 1e9 / seconds.max(1e-9)
    );
    let failures = failures.into_inner().unwrap();
    if !failures.is_empty() {
        for failure in &failures {
            eprintln!("woeq: failed {failure}");
        }
        return 1;
    }
    if produced != expected_bytes {
        eprintln!("woeq: wrote {produced} bytes, expected {expected_bytes}");
        return 1;
    }
    0
}

fn fail(error: Error) -> i32 {
    eprintln!("woeq: {error}");
    1
}
