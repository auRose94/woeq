//! A prompt run through a model from its archive on the GPU, and what follows it by greedy
//! choice. The logits go out as waeq's Python runtime writes them, to be laid beside them.
//!
//! ```text
//! cargo run --release --features hip --example hip_run -- ARCHIVE TOKENS_FILE OUT_PREFIX [NEW_TOKENS] [CHUNK]
//! ```
//!
//! `TOKENS_FILE` holds token ids, whitespace apart. `OUT_PREFIX.f32` gets the logits of every
//! position, float32 little-endian over the vocabulary, and `OUT_PREFIX.json` its shape; with
//! `NEW_TOKENS`, as many tokens are chosen after the prompt and written to `OUT_PREFIX.ids`,
//! with the time each took. The prompt is read `CHUNK` tokens at a time, 32 unless said, every
//! product of a chunk in one launch; with one, a token at a time. The launches here are a
//! layer's for a chunk, a few milliseconds on a model of billions of parameters, so none runs
//! long.

use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use woeq::container::Archive;
use woeq::hip::{Device, Matmul};
use woeq::pages::page_tensors;
use woeq::runner::{Qwen2, ordered};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: hip_run ARCHIVE TOKENS_FILE OUT_PREFIX [NEW_TOKENS] [CHUNK]");
        std::process::exit(2);
    }
    let archive = Archive::open(&args[1]).expect("open the archive");
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).expect("map the archive");
    let set = ordered(page_tensors(&archive).expect("the page tensors"));
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).expect("the products");
    let ids: Vec<u32> = std::fs::read_to_string(&args[2])
        .expect("read the tokens")
        .split_whitespace()
        .map(|t| t.parse().expect("a token id"))
        .collect();
    let new_tokens: usize = args
        .get(4)
        .map_or(0, |n| n.parse().expect("a number of tokens"));
    let chunk: usize = args
        .get(5)
        .map_or(32, |n| n.parse().expect("a number of tokens at a time"));
    let mut model = Qwen2::new(&archive, &set, ids.len() + new_tokens).expect("the model");

    let started = Instant::now();
    let mut logits = Vec::new();
    let mut last = Vec::new();
    let mut prompt_times = Vec::new();
    if chunk > 1 {
        logits = model.read(&mut matmul, &ids, chunk).expect("the prompt");
        let vocab = logits.len() / ids.len();
        last = logits[(ids.len() - 1) * vocab..].to_vec();
    } else {
        for &token in &ids {
            let one = Instant::now();
            last = model.forward(&mut matmul, token).expect("the forward");
            prompt_times.push(one.elapsed());
            logits.extend_from_slice(&last);
        }
    }
    let prompt_time = started.elapsed();
    if chunk > 1 {
        println!(
            "{} positions in {:?}, {} chunks of {chunk}: {} tokens a second",
            ids.len(),
            prompt_time,
            ids.len().div_ceil(chunk),
            ids.len() as f64 / prompt_time.as_secs_f64()
        );
    } else {
        println!(
            "{} positions in {:?}, a token at a time: {} tokens a second; the last took {:?}",
            ids.len(),
            prompt_time,
            ids.len() as f64 / prompt_time.as_secs_f64(),
            prompt_times.last().expect("a position")
        );
    }
    write_f32s(Path::new(&format!("{}.f32", args[3])), &logits);
    std::fs::write(
        Path::new(&format!("{}.json", args[3])),
        format!(
            "{{\"length\": {}, \"vocab\": {}, \"dtype\": \"f32\"}}\n",
            ids.len(),
            last.len()
        ),
    )
    .expect("write the shape");

    let mut chosen = Vec::new();
    let mut times = Vec::new();
    for _ in 0..new_tokens {
        let token = argmax(&last) as u32;
        let one = Instant::now();
        last = model.forward(&mut matmul, token).expect("the forward");
        times.push(one.elapsed());
        chosen.push(token);
    }
    if !chosen.is_empty() {
        std::fs::write(
            Path::new(&format!("{}.ids", args[3])),
            chosen
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
                + "\n",
        )
        .expect("write the tokens");
        let settled = median(&times[1..]);
        println!(
            "{} tokens by greedy choice in {:?}: {} tokens a second once going, the first after {:?}",
            chosen.len(),
            times.iter().sum::<Duration>(),
            1.0 / settled.as_secs_f64(),
            times[0]
        );
        println!("chosen: {chosen:?}");
    }
}

/// The index of the greatest value; the first of equals.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

fn median(times: &[Duration]) -> Duration {
    let mut sorted = times.to_vec();
    sorted.sort();
    sorted[sorted.len() / 2]
}

/// The values as float32 little-endian.
fn write_f32s(path: &Path, values: &[f32]) {
    let mut file = BufWriter::new(std::fs::File::create(path).expect("create the logits"));
    for value in values {
        file.write_all(&value.to_le_bytes())
            .expect("write the logits");
    }
}
