//! The HIP kernels checked and measured on an archive, with the care a GPU that also
//! drives a display asks for: the kernels are measured on small matrices first, and no
//! launch runs more work than the measured rate says fits in a fraction of a second.
//!
//! ```text
//! cargo run --release --features hip --example hip_bench -- ARCHIVE check [SAMPLE]
//! cargo run --release --features hip --example hip_bench -- ARCHIVE dense [REPEATS] [LAYERS]
//! cargo run --release --features hip --example hip_bench -- ARCHIVE moe [REPEATS]
//! cargo run --release --features hip --example hip_bench -- ARCHIVE waits [dense|moe]
//! cargo run --release --features hip --example hip_bench -- ARCHIVE batches [dense|moe] [INPUTS]
//! ```
//!
//! `dense` takes every page tensor of a text model's layers, what one token reads of a
//! dense model; `moe` what one token of a mixture-of-experts model touches (Flint's
//! layout: attention everywhere, the first two layers' dense MLPs, then six of the 256
//! experts of every other layer with the shared expert and the router).

use std::collections::BTreeMap;

use woeq::container::Archive;
use woeq::dtype::OutDtype;
use woeq::hip::{self, CHECK_LIMIT, Device, Matmul, pattern};
use woeq::pages::{PageSet, PageTensor, page_tensors};

/// Projected time one launch may take.
const CHUNK_SECONDS: f64 = 0.25;
/// Projected time the one tensor of a launch may take when it cannot be split.
const SINGLE_SECONDS: f64 = 2.0;
/// A launch that runs this long stops the run, before the driver's hang limit.
const ABORT_SECONDS: f64 = 4.0;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: hip_bench ARCHIVE check [SAMPLE] | profile [dense|moe] | dense [REPEATS] [LAYERS] | moe [REPEATS] | waits [dense|moe] | batches [dense|moe] [INPUTS]"
        );
        std::process::exit(2);
    }
    let archive = Archive::open(&args[1]).expect("open the archive");
    let device = Device::new().expect("a HIP device");
    println!(
        "device: {}, {} compute units, wave {}",
        device.name(),
        device.compute_units(),
        device.wave_size()
    );
    let mapped = device.map(archive.path()).expect("map the archive");
    let mut set = page_tensors(&archive).expect("the page tensors");
    // The kernels' tables take the pages of 8 bits on 16 knots; tensors on wider curves
    // are left out here, with a word.
    let before = set.tensors.len();
    set.tensors.retain(|t| {
        set.curves[t.curve].num_levels() <= hip::MAX_LEVELS
            && set.curves[t.curve].knots() <= hip::MAX_KNOTS
    });
    if set.tensors.len() < before {
        println!(
            "{} tensors left out, on curves beyond the kernels' tables",
            before - set.tensors.len()
        );
    }
    println!(
        "{} page tensors on {} curve{}, {} of them in the published pages, {} in runs of rows that fill whole pages",
        set.tensors.len(),
        set.curves.len(),
        if set.curves.len() == 1 { "" } else { "s" },
        set.tensors.iter().filter(|t| t.published()).count(),
        set.tensors.iter().filter(|t| t.tiled()).count(),
    );
    let mut matmul =
        Matmul::new(&mapped, &set, archive.payload_start()).expect("place the tensors");
    for (index, tensor) in set.tensors.iter().enumerate() {
        matmul.set_input(index, &pattern(tensor.cols() as usize));
    }
    let number = args.get(3).and_then(|n| n.parse::<usize>().ok());
    match args[2].as_str() {
        "check" => {
            let report = hip::check(&archive, &mut matmul, number.unwrap_or(12), CHECK_LIMIT)
                .expect("the check");
            println!("{report}");
            if !report.is_clean() {
                std::process::exit(1);
            }
        }
        "profile" => {
            // Where a pass's time goes: the token's tensors shape by shape.
            let kind = args.get(3).map_or("dense", String::as_str);
            let rate = probe(&mut matmul, &set);
            profile(&mut matmul, &set, kind, rate);
        }
        "waits" => {
            // What a launch and a wait cost, and what a pass spends on them.
            let kind = args.get(3).map_or("dense", String::as_str);
            let rate = probe(&mut matmul, &set);
            waits(&mut matmul, &set, kind, rate, OutDtype::BFloat16);
        }
        "batches" => {
            // What a pass costs for several inputs at once.
            let kind = args.get(3).map_or("dense", String::as_str);
            let only = args.get(4).and_then(|n| n.parse::<usize>().ok());
            batches(&mut matmul, &set, kind, only);
        }
        "dense" | "moe" => {
            let (repeats, limit) = match args.get(4).and_then(|n| n.parse::<u32>().ok()) {
                Some(layers) => (number.unwrap_or(5), layers),
                None => (number.unwrap_or(5), u32::MAX),
            };
            println!("measuring the kernels on the smallest matrices:");
            let rate = probe(&mut matmul, &set);
            println!("levels kept as float32:");
            bench(
                &mut matmul,
                &set,
                &args[2],
                repeats,
                OutDtype::Float32,
                limit,
                rate,
            );
            println!("levels rounded to bfloat16:");
            bench(
                &mut matmul,
                &set,
                &args[2],
                repeats,
                OutDtype::BFloat16,
                limit,
                rate,
            );
        }
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    }
}

fn layer_of(name: &str) -> Option<u32> {
    let at = name.find(".layers.")?;
    let rest = &name[at + 8..];
    rest[..rest.find('.')?].parse().ok()
}

/// The tensors one pass multiplies.
fn token_indices(set: &PageSet, kind: &str, limit: u32) -> Vec<u32> {
    let mut indices = Vec::new();
    for (i, t) in set.tensors.iter().enumerate() {
        let name = t.name.as_str();
        let layer = layer_of(name);
        let take = match kind {
            // Every page tensor of the text model except the embedding table, which a
            // token only gathers from, and the convolution, which is not a product. Qwen3.5
            // and 3.8 keep their layers under `language_model`, Qwen2.5 do not.
            "dense" => {
                let layers = name.starts_with("model.language_model.layers.")
                    || name.starts_with("model.layers.");
                (layers && !name.contains("conv1d") && layer.unwrap_or(u32::MAX) < limit)
                    || (name == "lm_head.weight" && limit == u32::MAX)
            }
            // What one token of Flint touches: attention in every layer, the first two
            // layers' dense MLPs, then in the other layers six of the 256 experts with
            // the shared expert and the router.
            _ => {
                let expert = name
                    .split(".mlp.experts.")
                    .nth(1)
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|e| e.parse::<u32>().ok());
                let dense_mlp = name.contains(".mlp.") && !name.contains("experts");
                let routed = name.contains(".mlp.experts.");
                let shared = name.contains(".mlp.shared_expert.");
                let router = name.ends_with(".mlp.gate.weight");
                let chosen = |expert: u32| {
                    (expert
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(layer.unwrap_or(0).wrapping_mul(40_503) >> 13)
                        % 256)
                        < 6
                };
                (dense_mlp && layer.unwrap_or(u32::MAX) < 2)
                    || ((shared || router) && layer.is_some_and(|l| l >= 2))
                    || (routed && expert.is_some_and(chosen))
                    || name.contains(".self_attn.")
                    || name == "lm_head.weight"
            }
        };
        if take && !name.starts_with("model.visual.") && !name.starts_with("mtp.") {
            indices.push(i as u32);
        }
    }
    indices
}

/// Measures the kernels on small matrices of ordinary shape, the smallest first, and
/// returns a quarter of the fastest rate seen, so that the plan errs towards smaller
/// launches.
fn probe(matmul: &mut Matmul, set: &PageSet) -> f64 {
    let mut ordinary: Vec<u32> = set
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.cols().is_multiple_of(8) && t.rows() >= 64)
        .map(|(i, _)| i as u32)
        .collect();
    ordinary.sort_by_key(|&i| set.tensors[i as usize].numel());
    let mut chosen: Vec<u32> = Vec::new();
    for floor in [0u64, 4 << 20, 32 << 20] {
        if let Some(&index) = ordinary
            .iter()
            .find(|&&i| set.tensors[i as usize].numel() >= floor)
            && !chosen.contains(&index)
        {
            chosen.push(index);
        }
    }
    assert!(
        !chosen.is_empty(),
        "no matrix of ordinary shape to measure the kernels on"
    );
    let mut fastest = 0.0f64;
    for index in chosen {
        let t = &set.tensors[index as usize];
        matmul
            .multiply(&[index], OutDtype::Float32)
            .expect("the probe launch");
        let seconds = matmul
            .multiply(&[index], OutDtype::Float32)
            .expect("the probe launch");
        assert!(
            seconds <= ABORT_SECONDS,
            "the probe launch took {seconds:.2} s: not running anything larger"
        );
        let rate = t.numel() as f64 / seconds.max(1e-9);
        fastest = fastest.max(rate);
        println!(
            "  probe {} [{},{}]: {} elements in {:.3} ms, {:.2} G elements/s, {}",
            t.name,
            t.rows(),
            t.cols(),
            t.numel(),
            seconds * 1e3,
            rate / 1e9,
            if t.published() {
                "the published kernel"
            } else {
                "the generic kernel"
            },
        );
    }
    fastest / 4.0
}

/// Splits `indices` into ranges the measured rate projects under `CHUNK_SECONDS`, refusing
/// a tensor that on its own projects over `SINGLE_SECONDS`.
fn plan(set: &PageSet, indices: &[u32], rate: f64) -> Result<Vec<(usize, usize)>, String> {
    let limit = rate * CHUNK_SECONDS;
    let mut ranges = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &index) in indices.iter().enumerate() {
        let numel = set.tensors[index as usize].numel();
        if numel as f64 > rate * SINGLE_SECONDS {
            return Err(format!(
                "{}: {numel} elements project at {:.2} s, over the {SINGLE_SECONDS} s one tensor may take",
                set.tensors[index as usize].name,
                numel as f64 / rate
            ));
        }
        if sum as f64 + numel as f64 > limit && i > start {
            ranges.push((start, i));
            start = i;
            sum = 0;
        }
        sum += numel;
    }
    if start < indices.len() {
        ranges.push((start, indices.len()));
    }
    Ok(ranges)
}

/// One pass over `indices` in planned launches. A launch that runs far longer than
/// projected stops the pass.
fn pass(
    matmul: &mut Matmul,
    set: &PageSet,
    indices: &[u32],
    rate: f64,
    dtype: OutDtype,
) -> Result<f64, String> {
    let ranges = plan(set, indices, rate)?;
    let mut total = 0.0;
    for (a, b) in ranges {
        let seconds = matmul
            .multiply(&indices[a..b], dtype)
            .map_err(|error| error.to_string())?;
        if seconds > ABORT_SECONDS {
            return Err(format!(
                "a launch took {seconds:.2} s, over the {ABORT_SECONDS} s limit; stopping"
            ));
        }
        total += seconds;
    }
    Ok(total)
}

/// The kernel [Matmul::multiply] gives a tensor.
fn kernel_of(t: &PageTensor) -> &'static str {
    if t.tiled() {
        "tiled"
    } else if t.published() {
        "published"
    } else {
        "generic"
    }
}

/// Times the token's tensors shape by shape, a shape's tensors in planned launches, and
/// prints the shapes that take the most of the pass.
fn profile(matmul: &mut Matmul, set: &PageSet, kind: &str, rate: f64) {
    let mut shapes: BTreeMap<(u64, u64), Vec<u32>> = BTreeMap::new();
    for index in token_indices(set, kind, u32::MAX) {
        let t = &set.tensors[index as usize];
        shapes.entry((t.rows(), t.cols())).or_default().push(index);
    }
    let mut lines = Vec::new();
    let mut total = 0.0;
    for ((rows, cols), group) in &shapes {
        let t = &set.tensors[group[0] as usize];
        // A warm-up, then the median of five passes over the shape.
        let mut times = Vec::new();
        for _ in 0..6 {
            times.push(pass(matmul, set, group, rate, OutDtype::BFloat16).expect("the pass"));
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let seconds = times[times.len() / 2];
        total += seconds;
        let elements: u64 = group.iter().map(|&i| set.tensors[i as usize].numel()).sum();
        lines.push((seconds, elements, rows, cols, group.len(), kernel_of(t)));
    }
    lines.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "{kind}, by shape: {} shapes, {:.2} ms in all",
        lines.len(),
        total * 1e3
    );
    println!("      ms   share  G elem/s  kernel    G elements  tensors  pages a row  shape");
    for (seconds, elements, rows, cols, count, kernel) in lines.iter().take(22) {
        println!(
            "{:8.3} {:6.1}% {:9.1}  {:<9} {:12.3} {:8} {:12}  [{rows}, {cols}]",
            seconds * 1e3,
            seconds / total * 100.0,
            (*elements as f64) / seconds / 1e9,
            kernel,
            *elements as f64 / 1e9,
            count,
            cols.div_ceil(512),
        );
    }
    let more = lines.len().saturating_sub(22);
    if more > 0 {
        let rest: f64 = lines[22..].iter().map(|line| line.0).sum();
        println!("  ... {more} more shapes, {:.3} ms", rest * 1e3);
    }
}

/// What one launch and one wait cost on this device, measured on the smallest matrix of
/// ordinary shape; and what a pass of the token's tensors spends beyond its products when its
/// launches are the fewest, when each layer's are waited for as they are made, and when they
/// are all queued and waited for together. The medians of nine passes after a warm-up.
fn waits(matmul: &mut Matmul, set: &PageSet, kind: &str, rate: f64, dtype: OutDtype) {
    let small = set
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.cols().is_multiple_of(8) && t.rows() >= 64)
        .map(|(i, _)| i as u32)
        .min_by_key(|&i| set.tensors[i as usize].numel())
        .expect("a matrix of ordinary shape to measure a launch on");
    let t = &set.tensors[small as usize];
    let latency = matmul.latency(small, 200).expect("the latency");
    println!(
        "one launch of {} [{},{}]: the launch call {:.1} us; the wait after it {:.1} us for the device, {:.1} us for the stream, {:.1} us for a flag",
        t.name,
        t.rows(),
        t.cols(),
        latency.launch * 1e6,
        latency.device * 1e6,
        latency.stream * 1e6,
        latency.poll * 1e6
    );
    // What the stream charges for a launch by itself: ten thousand of nothing, queued.
    let mut nothing = Vec::new();
    for _ in 0..30 {
        let started = std::time::Instant::now();
        for _ in 0..10_000 {
            matmul.launch_nothing().expect("the launch");
        }
        matmul.wait().expect("the wait");
        nothing.push(started.elapsed().as_secs_f64() * 1e6 / 10_000.0);
    }
    nothing.remove(0);
    nothing.sort_by(|a, b| a.total_cmp(b));
    println!(
        "a launch of nothing, ten thousand queued: {:.2} us a launch",
        nothing[nothing.len() / 2]
    );

    let indices = token_indices(set, kind, u32::MAX);
    let mut groups: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
    for &i in &indices {
        groups
            .entry(layer_of(&set.tensors[i as usize].name))
            .or_default()
            .push(i);
    }
    let layers: Vec<&[u32]> = groups.values().map(Vec::as_slice).collect();
    let launches = layers
        .iter()
        .map(|layer| matmul.launches(layer))
        .sum::<usize>();
    let median = |values: &mut Vec<f64>| {
        values.sort_by(|a, b| a.total_cmp(b));
        values[values.len() / 2]
    };

    // A pass a layer at a time, each layer's launches made together: waited for as they are
    // made, or left to queue until the pass is done.
    let layered = |matmul: &mut Matmul, queue: bool| -> Result<f64, String> {
        let started = std::time::Instant::now();
        for layer in &layers {
            if queue {
                matmul
                    .launch(layer, dtype)
                    .map_err(|error| error.to_string())?;
            } else {
                matmul
                    .multiply(layer, dtype)
                    .map_err(|error| error.to_string())?;
            }
        }
        if queue {
            matmul.wait().map_err(|error| error.to_string())?;
        }
        let seconds = started.elapsed().as_secs_f64();
        if seconds > ABORT_SECONDS {
            return Err(format!(
                "the pass took {seconds:.2} s, over the {ABORT_SECONDS} s limit; stopping"
            ));
        }
        Ok(seconds)
    };
    let mut fewest = Vec::new();
    let mut waited = Vec::new();
    let mut queued = Vec::new();
    for _ in 0..10 {
        fewest.push(pass(matmul, set, &indices, rate, dtype).expect("the pass") * 1e3);
        waited.push(layered(matmul, false).expect("the pass") * 1e3);
        queued.push(layered(matmul, true).expect("the pass") * 1e3);
    }
    // The first pass of each warmed the caches up.
    for values in [&mut fewest, &mut waited, &mut queued] {
        values.remove(0);
    }
    let (fewest, waited, queued) = (
        median(&mut fewest),
        median(&mut waited),
        median(&mut queued),
    );
    let beyond = |ms: f64| (ms - fewest) * 1e3 / layers.len() as f64;
    println!(
        "{kind}: fewest launches {fewest:.3} ms; a layer at a time, {launches} launches over {} groups, each waited for: \
         {waited:.3} ms, {:.1} us a group beyond the products; the same launches queued and waited for once: \
         {queued:.3} ms, {:.1} us a group",
        layers.len(),
        beyond(waited),
        beyond(queued)
    );

    // How much of the fewest launches' time is the order they go in: the same tensors a
    // group at a time, in one launch.
    let grouped: Vec<u32> = layers
        .iter()
        .flat_map(|layer| layer.iter().copied())
        .collect();
    if grouped != indices {
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..10 {
            for (out, range) in times.iter_mut().zip([&grouped[..], &indices[..]]) {
                out.push(pass(matmul, set, range, rate, dtype).expect("the pass") * 1e3);
            }
        }
        for values in &mut times {
            values.remove(0);
        }
        println!(
            "  the same groups in one launch: {:.3} ms a group at a time, {:.3} ms in the set's order",
            median(&mut times[0]),
            median(&mut times[1])
        );
    }
}

/// What a pass of the token's tensors costs for several inputs at once: a layer's tensors in
/// one launch each, first for one input through the kernels for one and through those for a
/// batch, then for more and more inputs together. The more share a launch, the less of an
/// input's time is the weights, which are read once whatever the count; what is left is the
/// products' arithmetic. The medians of five passes after a warm-up; a count whose pass is
/// projected over [CHUNK_SECONDS] a layer is not launched, and one that runs over
/// [ABORT_SECONDS] stops the run. With `only`, that count of inputs alone is measured.
fn batches(matmul: &mut Matmul, set: &PageSet, kind: &str, only: Option<usize>) {
    let indices = token_indices(set, kind, u32::MAX);
    let mut groups: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
    for &i in &indices {
        groups
            .entry(layer_of(&set.tensors[i as usize].name))
            .or_default()
            .push(i);
    }
    let layers: Vec<Vec<u32>> = groups.into_values().collect();
    let elements: u64 = indices
        .iter()
        .map(|&i| set.tensors[i as usize].numel())
        .sum();
    let median = |values: &mut Vec<f64>| {
        values.sort_by(|a, b| a.total_cmp(b));
        values[values.len() / 2]
    };
    let single = |matmul: &mut Matmul| {
        let started = std::time::Instant::now();
        for layer in &layers {
            matmul.multiply(layer, OutDtype::Float32).expect("the pass");
        }
        started.elapsed().as_secs_f64()
    };
    let batched = |matmul: &mut Matmul| {
        let started = std::time::Instant::now();
        let mut slowest = 0.0f64;
        for layer in &layers {
            let one = std::time::Instant::now();
            matmul
                .multiply_batch(layer, OutDtype::Float32)
                .expect("the pass");
            slowest = slowest.max(one.elapsed().as_secs_f64());
        }
        let seconds = started.elapsed().as_secs_f64();
        assert!(
            slowest < ABORT_SECONDS,
            "a layer's launch ran {slowest:.2} s, over the {ABORT_SECONDS} s limit; stopping"
        );
        seconds
    };
    for _ in 0..2 {
        single(matmul);
    }
    let mut times = Vec::new();
    for _ in 0..5 {
        times.push(single(matmul));
    }
    let one = median(&mut times);
    println!(
        "{kind}: one input through the kernels for one, {:.3} ms a pass over {} layers, {elements} weights read",
        one * 1e3,
        layers.len()
    );
    let mut an_input = 0.0;
    for batch in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
        if only.is_some_and(|n| n != batch) {
            continue;
        }
        if an_input > 0.0 && an_input * batch as f64 / layers.len() as f64 > CHUNK_SECONDS {
            println!(
                "  {batch} inputs: {:.3} s a layer projected, over the {CHUNK_SECONDS} s a launch may take; not launched",
                an_input * batch as f64 / layers.len() as f64
            );
            break;
        }
        for &i in &indices {
            let cols = set.tensors[i as usize].cols() as usize;
            matmul.set_inputs(i as usize, &vec![0.5; batch * cols]);
        }
        batched(matmul);
        let mut times = Vec::new();
        for _ in 0..5 {
            times.push(batched(matmul));
        }
        let seconds = median(&mut times);
        an_input = seconds / batch as f64;
        println!(
            "  {batch:>3} inputs at once: {:.3} ms a pass, {:7.3} ms an input, {:.2} of the pass for one per input; {:.3} T multiplies a second",
            seconds * 1e3,
            an_input * 1e3,
            an_input / one,
            elements as f64 * batch as f64 / seconds / 1e12
        );
    }
}

fn bench(
    matmul: &mut Matmul,
    set: &PageSet,
    kind: &str,
    repeats: usize,
    dtype: OutDtype,
    limit: u32,
    rate: f64,
) {
    let indices = token_indices(set, kind, limit);
    // A tensor's curves are its knot values, or a record tensor's records with their tables.
    let bytes: u64 = indices.iter().map(|&i| set.bytes(i as usize)).sum();
    let elements: u64 = indices
        .iter()
        .map(|&i| set.tensors[i as usize].numel())
        .sum();
    let mut groups: BTreeMap<Option<u32>, Vec<u32>> = BTreeMap::new();
    for &i in &indices {
        groups
            .entry(layer_of(&set.tensors[i as usize].name))
            .or_default()
            .push(i);
    }
    println!(
        "{kind}: {} tensors, {:.3} G elements, {:.2} GiB of packed weights, {} groups; projected {:.1} ms a pass",
        indices.len(),
        elements as f64 / 1e9,
        bytes as f64 / 1073741824.0,
        groups.len(),
        elements as f64 / rate * 1e3,
    );
    for (label, per_layer) in [
        ("fewest launches", false),
        ("launches kept inside a layer", true),
    ] {
        let mut times = Vec::new();
        let mut failure = Ok(());
        for _ in 0..=repeats {
            let total = if per_layer {
                groups
                    .values()
                    .map(|group| pass(matmul, set, group, rate, dtype))
                    .collect::<Result<Vec<f64>, String>>()
                    .map(|parts| parts.iter().sum())
            } else {
                pass(matmul, set, &indices, rate, dtype)
            };
            match total {
                Ok(seconds) => times.push(seconds * 1000.0),
                Err(error) => {
                    failure = Err(error);
                    break;
                }
            }
        }
        if let Err(error) = failure {
            println!("  {label}: stopped: {error}");
            continue;
        }
        // The first pass warmed the file's pages; what follows is the measurement.
        times.remove(0);
        times.sort_by(|a, b| a.total_cmp(b));
        let median = times[times.len() / 2];
        println!(
            "  {label}: median {median:.2} ms a pass, {:.1} tok/s, {:.0} GiB/s, {:.1} G elements/s",
            1000.0 / median,
            bytes as f64 / 1073741824.0 / (median / 1000.0),
            elements as f64 / 1e9 / (median / 1000.0),
        );
    }
}
