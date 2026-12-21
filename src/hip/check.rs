//! The kernels against the CPU decoder — and, for a tensor whose curves are page records,
//! against the record's own expansion ([crate::record], held to waeq's golden pages), the
//! same chain the kernels run, so the check stays independent of the decoder's page path.

use std::fmt;
use std::time::Instant;

use crate::bits;
use crate::container::Archive;
use crate::convert::{Bf16, F16};
use crate::decode::{DecodeOptions, decode_named};
use crate::dtype::OutDtype;
use crate::error::Result;
use crate::pages::{PageRecord, PageTensor};
use crate::record::{self, Layout};
use crate::spline::PageCurve;
use crate::tensor::{Tensor, view_ref};

use super::Matmul;
use super::matmul::Kernel;

/// Tensors up to this many elements take part in a check, so that every launch there is
/// small whatever the kernel's speed.
pub const CHECK_LIMIT: u64 = 16 << 20;

/// What a run of [check] found.
#[derive(Debug, Default)]
pub struct Check {
    /// Tensors checked.
    pub tensors: usize,
    /// Tensors whose decode on the GPU differs from the CPU decoder's, with the dtype.
    pub dense: Vec<String>,
    /// Tensors whose product from another kernel, or from a batch's, differs from the
    /// generic kernel's for the same input.
    pub products: Vec<String>,
    /// Tensors whose first page's table differs from the curve's levels.
    pub tables: Vec<String>,
    /// The largest error of a product against a product of the CPU decoder's weights in
    /// double precision, relative to the largest output of its tensor.
    pub worst_product_error: f64,
    /// The longest launch, in seconds.
    pub slowest_launch: f64,
}

impl Check {
    /// Whether every value matched: no decode, product or table differs.
    pub fn is_clean(&self) -> bool {
        self.dense.is_empty() && self.products.is_empty() && self.tables.is_empty()
    }
}

impl fmt::Display for Check {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} tensors checked, {} dense mismatches, {} product mismatches, {} table mismatches, \
             worst product error relative {:.2e}, slowest launch {:.3} s",
            self.tensors,
            self.dense.len(),
            self.products.len(),
            self.tables.len(),
            self.worst_product_error,
            self.slowest_launch,
        )?;
        for name in &self.dense {
            write!(f, "\n  the decode differs: {name}")?;
        }
        for name in &self.products {
            write!(f, "\n  the product differs: {name}")?;
        }
        for name in &self.tables {
            write!(f, "\n  the table differs: {name}")?;
        }
        Ok(())
    }
}

/// An input of `cols` values: the same pattern every time, so that a run can be repeated.
pub fn pattern(cols: usize) -> Vec<f32> {
    seeded(cols, 0x9E37_79B9_7F4A_7C15)
}

/// [pattern] from another seed, for the other inputs of a batch.
fn seeded(cols: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..cols)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / 16_777_216.0 - 1.0) * 2.0
        })
        .collect()
}

/// The tensor's values as float32.
fn floats(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        OutDtype::Float32 => view_ref::<f32>(&tensor.data).to_vec(),
        OutDtype::Float16 => view_ref::<F16>(&tensor.data)
            .iter()
            .map(|v| v.to_f32())
            .collect(),
        OutDtype::BFloat16 => view_ref::<Bf16>(&tensor.data)
            .iter()
            .map(|v| v.to_f32())
            .collect(),
        OutDtype::Float64 => view_ref::<f64>(&tensor.data)
            .iter()
            .map(|v| *v as f32)
            .collect(),
    }
}

/// `W x` a row at a time in double precision, from weights given as float32.
fn reference_product(weights: &[f32], input: &[f32], rows: usize) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            weights[r * input.len()..][..input.len()]
                .iter()
                .zip(input)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum()
        })
        .collect()
}

/// The layout of a tensor's records, as its [PageRecord] holds it.
fn layout_of(record: &PageRecord) -> Layout {
    Layout {
        width: record.width,
        curves: record.curves,
        inner_bits: record.inner_bits,
    }
}

/// A record tensor's table of curves and the steps of its six inner knots.
fn record_tables(archive: &Archive, record: &PageRecord) -> Result<(Vec<i16>, Vec<u8>)> {
    let templates = archive.read_array(&record.curve_templates)?;
    let templates: Vec<i16> = view_ref::<i16>(&templates).to_vec();
    let steps = archive.read_array(&record.curve_steps)?;
    Ok((templates, steps))
}

/// The knots of a tensor's first page as float32: its float16 knot values, or — when its
/// curves are records — the expansion of its first record, which [crate::record] gives.
fn first_page_knots(
    archive: &Archive,
    tensor: &PageTensor,
    record: Option<&PageRecord>,
) -> Result<Vec<f32>> {
    match record {
        None => {
            let mut bytes = vec![0u8; tensor.knots * 2];
            archive.read_slice(&tensor.y_knots, 0, &mut bytes)?;
            Ok(view_ref::<F16>(&bytes).iter().map(|v| v.to_f32()).collect())
        }
        Some(record) => {
            let layout = layout_of(record);
            let mut stream = vec![0u8; record::stream_bytes(1, record.width)];
            archive.read_slice(&record.knot_records, 0, &mut stream)?;
            let (templates, steps) = record_tables(archive, record)?;
            let bits = record::page_knots(
                &record::page_fields(&stream, 0, layout),
                &templates,
                &steps,
                layout,
            )?;
            Ok(bits.iter().map(|b| F16(*b).to_f32()).collect())
        }
    }
}

/// The levels of a tensor's first page as the CPU curve gives them.
fn page_levels(
    archive: &Archive,
    tensor: &PageTensor,
    record: Option<&PageRecord>,
    curve: &PageCurve,
) -> Result<Vec<f32>> {
    let knots = first_page_knots(archive, tensor, record)?;
    let mut work = vec![0.0; 2 * tensor.knots];
    let mut levels = vec![0.0; curve.num_levels()];
    curve.level_values(&knots, &mut work, &mut levels)?;
    Ok(levels)
}

/// The tensor's values as float32 with its levels rounded to `dtype`: the CPU decoder's,
/// when it reads the tensor. When its curves are records, from the record's expansion: the
/// knots as [crate::record] gives them, the levels as the curve evaluates them, gathered
/// from the coordinates as the decoder gathers them — the same chain the kernels run,
/// each piece of it held to the Python decoder's bits by the golden files.
fn decoded_values(
    archive: &Archive,
    tensor: &PageTensor,
    record: Option<&PageRecord>,
    curve: &PageCurve,
    name: &str,
    dtype: OutDtype,
) -> Result<Vec<f32>> {
    let Some(record) = record else {
        return Ok(floats(&decode_named(
            archive,
            name,
            &DecodeOptions::new(dtype),
        )?));
    };
    let layout = layout_of(record);
    let stream = archive.read_array(&record.knot_records)?;
    let (templates, steps) = record_tables(archive, record)?;
    let knots = record::knot_bits(&stream, tensor.num_pages, &templates, &steps, layout)?;
    let numel = tensor.numel() as usize;
    let mut values = vec![0.0f32; numel];
    let mut work = vec![0.0; 2 * curve.knots()];
    let mut levels = vec![0.0; curve.num_levels()];
    let mut table = vec![0.0f32; curve.num_levels()];
    let mut fields = vec![0u8; tensor.page_size];
    let packed = archive.read_array(&tensor.packed_idx)?;
    for page in 0..tensor.num_pages {
        let knots: Vec<f32> = knots[page].iter().map(|b| F16(*b).to_f32()).collect();
        curve.level_values(&knots, &mut work, &mut levels)?;
        for (slot, value) in table.iter_mut().zip(&levels) {
            *slot = match dtype {
                OutDtype::Float16 => F16::from_f32(*value).to_f32(),
                OutDtype::BFloat16 => Bf16::from_f32(*value).to_f32(),
                _ => *value,
            };
        }
        bits::unpack_range(
            &packed,
            page * tensor.page_size,
            tensor.page_size,
            tensor.bits,
            &mut fields,
        )?;
        let base = page * tensor.page_size;
        let take = tensor.page_size.min(numel - base);
        for (slot, field) in values[base..base + take].iter_mut().zip(&fields[..take]) {
            *slot = table[*field as usize & (curve.num_levels() - 1)];
        }
    }
    Ok(values)
}

/// The larger of two errors, a not-a-number over any number: a maximum would pass it over.
fn worse(error: f64, other: f64) -> f64 {
    if other.is_nan() || other > error {
        other
    } else {
        error
    }
}

/// The first six rows at which two products differ, for a run with `WOEQ_HIP_DEBUG` set.
fn first_differences(a: &[f32], b: &[f32]) -> String {
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x.to_bits() != y.to_bits())
        .map(|(r, (x, y))| format!("{r}: {x:.6e} vs {y:.6e}"))
        .take(6)
        .collect::<Vec<_>>()
        .join(" | ")
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Checks the kernels against the CPU decoder on up to `sample` of the tensors of at most
/// `limit` elements, spread over the set. Every tensor checked gets [pattern] for its
/// input, so that the products are of something.
///
/// - The decode on the GPU is the CPU decoder's bits, in float32, float16 and bfloat16.
/// - A product is close to a product of the CPU decoder's weights in double precision.
/// - On the published pages, the published kernel's product is the generic kernel's bits,
///   and its table for the first page is the curve's levels.
/// - On the rows that fill whole pages, in runs of one row or two and at every width the
///   tiled kernel takes, its product is the generic kernel's bits too.
/// - Three inputs at once through the batch's kernels, the generic one's and, on the rows
///   that are whole pages, the one for runs of one row: every input's product is the bits of
///   that input's product alone.
/// - No kernel passes on what another left: every product starts from a value no product
///   gives, so a kernel that leaves part of its output unwritten is caught.
pub fn check(archive: &Archive, matmul: &mut Matmul, sample: usize, limit: u64) -> Result<Check> {
    let mut report = Check::default();
    let candidates: Vec<usize> = matmul
        .tensors()
        .iter()
        .enumerate()
        .filter(|(_, t)| t.numel() <= limit)
        .map(|(i, _)| i)
        .collect();
    let step = (candidates.len() / sample).max(1);
    for index in candidates.into_iter().step_by(step).take(sample) {
        let (name, cols, rows, published, tiled, whole_rows, record) = {
            let t = &matmul.tensors()[index];
            (
                t.name.clone(),
                t.cols() as usize,
                t.rows() as usize,
                t.published(),
                t.tiled(),
                t.tiled() && t.run_rows() == Some(1),
                matmul.record(index).cloned(),
            )
        };
        let input = pattern(cols);
        matmul.set_input(index, &input);

        // The decode, against the CPU decoder's bytes — or, for a record tensor, against
        // the record's own expansion, which keeps the check off the decoder's page path.
        let mut weights = Vec::new();
        for dtype in [OutDtype::Float32, OutDtype::Float16, OutDtype::BFloat16] {
            let started = Instant::now();
            let got = matmul.decode(index, dtype)?;
            report.slowest_launch = report.slowest_launch.max(started.elapsed().as_secs_f64());
            let want = decoded_values(
                archive,
                &matmul.tensors()[index],
                record.as_ref(),
                matmul.curve(index),
                &name,
                dtype,
            )?;
            if same_bits(&got, &want) {
                if dtype == OutDtype::Float32 {
                    weights = want;
                }
            } else {
                report.dense.push(format!("{name} as {dtype:?}"));
            }
        }
        if weights.is_empty() {
            // Nothing on the GPU matches the decoder for this tensor; its products would
            // only say so again.
            continue;
        }

        // The products: the generic kernel's against the decoder's weights, and the other
        // kernels' against the generic kernel's.
        let scale = reference_product(&weights, &input, rows)
            .iter()
            .fold(0.0f64, |s, v| s.max(v.abs()));
        for dtype in [OutDtype::Float32, OutDtype::BFloat16] {
            let rounded: Vec<f32> = match dtype {
                OutDtype::BFloat16 => weights
                    .iter()
                    .map(|w| Bf16::from_f32(*w).to_f32())
                    .collect(),
                _ => weights.clone(),
            };
            let reference = reference_product(&rounded, &input, rows);
            matmul.poison_output(index)?;
            let started = Instant::now();
            matmul.multiply_with(&[index as u32], dtype, Kernel::Generic)?;
            report.slowest_launch = report.slowest_launch.max(started.elapsed().as_secs_f64());
            let generic = matmul.output(index).to_vec();
            let error = generic
                .iter()
                .zip(&reference)
                .fold(0.0f64, |e, (y, w)| worse(e, (f64::from(*y) - w).abs()));
            let relative = if scale > 0.0 { error / scale } else { error };
            report.worst_product_error = worse(report.worst_product_error, relative);

            for (kernel, takes) in [(Kernel::Published, published), (Kernel::Tiled, tiled)] {
                if !takes {
                    continue;
                }
                matmul.poison_output(index)?;
                matmul.multiply_with(&[index as u32], dtype, kernel)?;
                let got = matmul.output(index).to_vec();
                if !same_bits(&generic, &got) {
                    if std::env::var_os("WOEQ_HIP_DEBUG").is_some() {
                        eprintln!(
                            "  {name} {dtype:?} {kernel:?}: {}",
                            first_differences(&generic, &got)
                        );
                    }
                    report
                        .products
                        .push(format!("{name} as {dtype:?}, {kernel:?}"));
                }
            }
        }

        // The batch: three inputs at once through each of the batch's kernels, every one of
        // them from what no product gives, against each input's product alone.
        for dtype in [OutDtype::Float32, OutDtype::BFloat16] {
            let inputs = [input.clone(), seeded(cols, 1), seeded(cols, 2)];
            let mut alone = Vec::new();
            for values in &inputs {
                matmul.set_input(index, values);
                matmul.multiply_with(&[index as u32], dtype, Kernel::Generic)?;
                alone.push(matmul.output(index).to_vec());
            }
            let mut all = Vec::new();
            for values in &inputs {
                all.extend_from_slice(values);
            }
            matmul.set_inputs(index, &all);
            for (tiled_batch, kernel) in [(false, "generic"), (true, "runs of one row")] {
                if tiled_batch && !whole_rows {
                    continue;
                }
                matmul.poison_batch_outputs()?;
                let started = Instant::now();
                matmul.multiply_batch_with(&[index as u32], dtype, tiled_batch)?;
                report.slowest_launch = report.slowest_launch.max(started.elapsed().as_secs_f64());
                for (at, want) in alone.iter().enumerate() {
                    let got = matmul.batch_outputs(at, 0, rows);
                    if !same_bits(want, got) {
                        report.products.push(format!(
                            "{name} as {dtype:?}, the batch's kernel for {kernel}, input {at}"
                        ));
                    }
                }
            }
        }

        // The published kernel's table for the first page, against the curve.
        if published {
            let levels = page_levels(
                archive,
                &matmul.tensors()[index],
                record.as_ref(),
                matmul.curve(index),
            );
            if !same_bits(&matmul.table(index, 0)?, &levels?) {
                report.tables.push(name.clone());
            }
        }
        report.tensors += 1;
    }
    Ok(report)
}
