//! Synthesizing tensors from an archive, following the decoders of the Python runtime.

use serde_json::Value;

use crate::bits;
use crate::container::{Archive, ArrayInfo, Entry, meta_f64_list, meta_u64};
use crate::convert::{Bf16, Element, F16};
use crate::dtype::{Dtype, OutDtype};
use crate::error::{Error, Result};
use crate::lookup::Lookup;
use crate::pages::{PageCurves, PageSet, PageTensor, Params};
use crate::parallel::{self, Chunk};
use crate::quantile::LevelCurve;
use crate::spline::PageCurve;
use crate::tensor::{Tensor, aligned_zeroes, view_mut, view_ref};
use crate::trajectory::{WEIGHT_FLOOR, basis_weights_at_x, member_depth};

/// Pages one decode job reads at a time: about 2 MiB of 4-bit coordinates, so a
/// worker's buffers stay small next to the tensor they fill.
pub const CHUNK_PAGES: usize = 4096;

/// Run the body with `E` bound to the element type of each output dtype.
macro_rules! with_element {
    ($dtype:expr, $E:ident => $body:expr) => {
        match $dtype {
            OutDtype::Float32 => {
                type $E = f32;
                $body
            }
            OutDtype::Float64 => {
                type $E = f64;
                $body
            }
            OutDtype::BFloat16 => {
                type $E = Bf16;
                $body
            }
            OutDtype::Float16 => {
                type $E = F16;
                $body
            }
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Dtype of the decoded elements: the Python loader's `dtype`.
    pub dtype: OutDtype,
    /// Threads that decode one tensor's pages. The result is the same for any count.
    pub workers: usize,
}

impl DecodeOptions {
    pub fn new(dtype: OutDtype) -> DecodeOptions {
        DecodeOptions { dtype, workers: 1 }
    }

    pub fn with_workers(mut self, workers: usize) -> DecodeOptions {
        self.workers = workers.max(1);
        self
    }
}

/// The shape a standalone tensor decodes with. The Python decoder gives a passthrough
/// tensor the stored array's shape, which for a scalar is a one-element vector (numpy's
/// ascontiguousarray gives a 0-d array one dimension).
fn entry_shape(entry: &Entry) -> Result<Vec<u64>> {
    if entry.codec == "passthrough" {
        Ok(entry.array("weights")?.shape.clone())
    } else {
        Ok(entry.shape.clone())
    }
}

/// The shape of one member of a trajectory.
fn layer_shape(entry: &Entry) -> Result<Vec<u64>> {
    Ok(meta_f64_list(&entry.meta, "layer_shape", &entry.name)?
        .into_iter()
        .map(|d| d as u64)
        .collect())
}

/// The shape the named tensor decodes with: its own, or its trajectory's layer shape.
pub fn tensor_shape(archive: &Archive, name: &str) -> Result<Vec<u64>> {
    let (entry, member) = archive.lookup(name)?;
    match member {
        Some(_) => layer_shape(entry),
        None => entry_shape(entry),
    }
}

/// The part of a caller's buffer that holds `numel` elements of `dtype`, if it fits.
fn output_slice(buffer: &mut [u8], numel: u64, dtype: OutDtype) -> Result<&mut [u8]> {
    let needed = numel as usize * dtype.size();
    if buffer.len() < needed {
        return Err(Error::Format(format!(
            "the output holds {} bytes, fewer than the {needed} for {numel} elements as {}",
            buffer.len(),
            dtype.name()
        )));
    }
    Ok(&mut buffer[..needed])
}

/// Decode a standalone tensor into a new buffer.
pub fn decode_entry(archive: &Archive, entry: &Entry, options: &DecodeOptions) -> Result<Tensor> {
    let mut tensor = Tensor::zeros(entry_shape(entry)?, options.dtype);
    decode_entry_into(archive, entry, options, &mut tensor.data)?;
    Ok(tensor)
}

/// Decode a standalone tensor into `out`, which needs room for the entry's elements.
pub fn decode_entry_into(
    archive: &Archive,
    entry: &Entry,
    options: &DecodeOptions,
    out: &mut [u8],
) -> Result<()> {
    if entry.is_trajectory() {
        return Err(Error::Unsupported(format!(
            "entry {:?} is a trajectory: decode one of its members",
            entry.name
        )));
    }
    let blob = Blob {
        entry,
        prefix: "",
        meta: &entry.meta,
        shape: &entry.shape,
        codec: entry.codec.as_str(),
    };
    decode_blob_into(archive, &blob, options, out)
}

/// Decode member `member` of a trajectory into a new buffer: the member at its stored
/// depth, or at `x`.
pub fn decode_member(
    archive: &Archive,
    entry: &Entry,
    member: usize,
    x: Option<f64>,
    options: &DecodeOptions,
) -> Result<Tensor> {
    let mut tensor = Tensor::zeros(layer_shape(entry)?, options.dtype);
    decode_member_into(archive, entry, member, x, options, &mut tensor.data)?;
    Ok(tensor)
}

/// Decode member `member` of a trajectory into `out`, which needs room for one layer.
pub fn decode_member_into(
    archive: &Archive,
    entry: &Entry,
    member: usize,
    x: Option<f64>,
    options: &DecodeOptions,
    out: &mut [u8],
) -> Result<()> {
    if !entry.is_trajectory() {
        return Err(Error::Format(format!(
            "entry {:?} is not a trajectory",
            entry.name
        )));
    }
    if member >= entry.member_names.len() {
        return Err(Error::Format(format!(
            "trajectory {:?} has {} members, not one number {member}",
            entry.name,
            entry.member_names.len()
        )));
    }
    let x = x.unwrap_or_else(|| member_depth(entry, member));
    let weights = basis_weights_at_x(entry, x, None)?;
    combine_into(archive, entry, &weights, options, out)
}

/// Decode the tensor of that name into a new buffer, standalone or a trajectory member.
pub fn decode_named(archive: &Archive, name: &str, options: &DecodeOptions) -> Result<Tensor> {
    let mut tensor = Tensor::zeros(tensor_shape(archive, name)?, options.dtype);
    decode_named_into(archive, name, options, &mut tensor.data)?;
    Ok(tensor)
}

/// Decode the tensor of that name into `out`: the bytes Python's loader would hand to
/// torch, written where the caller wants them. A trajectory member is evaluated at
/// depth `x` when given, otherwise at its own.
pub fn decode_named_into(
    archive: &Archive,
    name: &str,
    options: &DecodeOptions,
    out: &mut [u8],
) -> Result<()> {
    let (entry, member) = archive.lookup(name)?;
    match member {
        Some(member) => decode_member_into(archive, entry, member, None, options, out),
        None => decode_entry_into(archive, entry, options, out),
    }
}

/// `decode_named` with a trajectory member evaluated at depth `x` instead of its own.
pub fn decode_named_at(
    archive: &Archive,
    name: &str,
    x: Option<f64>,
    options: &DecodeOptions,
) -> Result<Tensor> {
    let mut tensor = Tensor::zeros(tensor_shape(archive, name)?, options.dtype);
    let (entry, member) = archive.lookup(name)?;
    match member {
        Some(member) => decode_member_into(archive, entry, member, x, options, &mut tensor.data)?,
        None => {
            if x.is_some() {
                return Err(Error::Unsupported(format!(
                    "{name:?} is not a trajectory member: it has no depth to evaluate at"
                )));
            }
            decode_entry_into(archive, entry, options, &mut tensor.data)?;
        }
    }
    Ok(tensor)
}

/// Whether the decoders here can decode the tensor of that name, by its codec: the
/// codecs `decode_blob_into` and `decode_basis_into` dispatch to, and no other.
fn supports(archive: &Archive, name: &str) -> bool {
    let Ok((entry, member)) = archive.lookup(name) else {
        return false;
    };
    let mode = || entry.meta.get("trajectory_mode").and_then(Value::as_str);
    match member {
        None => matches!(
            entry.codec.as_str(),
            "passthrough" | "spline_quantile" | "quantile_curve"
        ),
        Some(_) => match entry.codec.as_str() {
            "hybrid" => {
                matches!(mode(), Some("spline" | "chebyshev"))
                    && matches!(
                        entry
                            .meta
                            .get("sub_codec")
                            .and_then(Value::as_str)
                            .unwrap_or("quantile_curve"),
                        "spline_quantile" | "quantile_curve"
                    )
            }
            "layer_chebyshev" | "layer_spline" => true,
            _ => false,
        },
    }
}

/// The names among `names` this crate cannot decode yet: an archive its caller has
/// to read another way. One look at each entry's codec, before anything is decoded.
pub fn unsupported<S: AsRef<str>>(
    archive: &Archive,
    names: impl IntoIterator<Item = S>,
) -> Vec<String> {
    names
        .into_iter()
        .filter(|name| !supports(archive, name.as_ref()))
        .map(|name| name.as_ref().to_string())
        .collect()
}

/// Every tensor stored as `spline_quantile` pages, with the curve each is evaluated on, for
/// a backend that reads the pages where they lie (see [crate::pages]): a standalone entry,
/// or a trajectory member that is one basis tensor of its own. A member whose weights are
/// a combination is no page tensor, and other codecs are left out. A blob whose curves are
/// a page curve record lists with the record in [PageSet::records] and an empty `y_knots`.
pub(crate) fn page_tensors(archive: &Archive) -> Result<PageSet> {
    fn add(
        archive: &Archive,
        blob: &Blob,
        name: &str,
        set: &mut PageSet,
        curves_seen: &mut Vec<(usize, Vec<f32>)>,
    ) -> Result<()> {
        let geometry = page_meta(blob)?;
        // A tensor of no pages holds nothing to read; the decoder leaves it empty too.
        if geometry.num_pages == 0 || geometry.page_size == 0 {
            return Ok(());
        }
        let x_knots = read_f32_array(archive, blob.array("x_knots")?)?;
        // One curve per list of knots and count of levels: the levels are the width's.
        let levels = 1usize << geometry.bits;
        let curve = match curves_seen
            .iter()
            .position(|(seen, knots)| *seen == levels && knots == &x_knots)
        {
            Some(curve) => curve,
            None => {
                set.curves.push(PageCurve::new(&x_knots, levels)?);
                curves_seen.push((levels, x_knots));
                set.curves.len() - 1
            }
        };
        let knots = set.curves[curve].knots();
        // The curves: float16 knot values in `y_knots`, or a page curve record in their
        // place, whose arrays the set keeps for the backends that read the pages there.
        let (y_knots, record) = match crate::pages::page_curves(
            blob.entry,
            blob.prefix,
            blob.meta,
            name,
            geometry.num_pages,
            knots,
        )? {
            PageCurves::Knots(y_knots) => (y_knots, None),
            PageCurves::Record(record) => {
                // No knot values of its own: [PageSet::record] holds what the knots come
                // from, and the tensor's `y_knots` stands empty.
                let stand_in = ArrayInfo {
                    offset: 0,
                    length: 0,
                    shape: Vec::new(),
                    dtype: "uint8".into(),
                };
                (stand_in, Some(record))
            }
        };
        if let Some(record) = record {
            set.records.insert(name.to_string(), record);
        }
        let packed_idx = blob.array("packed_idx")?.clone();
        if packed_idx.dtype()? != Dtype::Uint8 {
            return Err(Error::Format(format!(
                "{name:?} stores coordinates that are not bytes"
            )));
        }
        set.tensors.push(PageTensor {
            name: name.to_string(),
            shape: blob.shape.to_vec(),
            bits: geometry.bits,
            page_size: geometry.page_size,
            num_pages: geometry.num_pages,
            knots,
            curve,
            y_knots,
            packed_idx,
        });
        Ok(())
    }

    let mut set = PageSet::default();
    let mut curves_seen: Vec<(usize, Vec<f32>)> = Vec::new();
    for entry in &archive.manifest().entries {
        if entry.is_trajectory() {
            let sub_codec = entry
                .meta
                .get("sub_codec")
                .and_then(Value::as_str)
                .unwrap_or("quantile_curve");
            if sub_codec != "spline_quantile" {
                continue;
            }
            let shape = layer_shape(entry)?;
            let metas = entry
                .meta
                .get("sub_metas")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    Error::Format(format!(
                        "trajectory {:?} has no meta for its basis tensors",
                        entry.name
                    ))
                })?;
            for (k, name) in entry.member_names.iter().enumerate() {
                // At its own depth the member's weights make it one basis tensor, or it is
                // a combination and no page tensor of its own.
                let weights = basis_weights_at_x(entry, member_depth(entry, k), None)?;
                if only_unit_basis(&weights) != Some(k) {
                    continue;
                }
                let meta = metas.get(k).ok_or_else(|| {
                    Error::Format(format!(
                        "trajectory {:?} has no meta for basis {k}",
                        entry.name
                    ))
                })?;
                let blob = Blob {
                    entry,
                    prefix: &format!("basis_{k}."),
                    meta,
                    shape: &shape,
                    codec: sub_codec,
                };
                add(archive, &blob, name, &mut set, &mut curves_seen)?;
            }
        } else if entry.codec == "spline_quantile" {
            let blob = Blob {
                entry,
                prefix: "",
                meta: &entry.meta,
                shape: &entry.shape,
                codec: &entry.codec,
            };
            add(archive, &blob, &entry.name, &mut set, &mut curves_seen)?;
        }
    }
    Ok(set)
}

/// One blob as the decoders see it: a standalone tensor, or one basis tensor of a
/// trajectory, whose arrays carry a `basis_k.` prefix and whose meta is its own.
struct Blob<'a> {
    entry: &'a Entry,
    prefix: &'a str,
    meta: &'a Value,
    shape: &'a [u64],
    codec: &'a str,
}

impl Blob<'_> {
    fn array(&self, name: &str) -> Result<&ArrayInfo> {
        self.entry.array(&format!("{}{}", self.prefix, name))
    }

    fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// `sum_k w_k B_k` into `out`, skipping basis tensors of negligible weight, as
/// `combine_basis` does.
fn combine_into(
    archive: &Archive,
    entry: &Entry,
    weights: &[f32],
    options: &DecodeOptions,
    buffer: &mut [u8],
) -> Result<()> {
    let layer_shape = layer_shape(entry)?;
    let numel: u64 = layer_shape.iter().product();
    let out = output_slice(buffer, numel, options.dtype)?;
    if let Some(k) = only_unit_basis(weights) {
        return decode_basis_into(
            archive,
            entry,
            k,
            &layer_shape,
            options.dtype,
            options.workers,
            out,
        );
    }
    // The thresholds compare Python floats, so they are applied in double precision.
    let active: Vec<(usize, f32)> = weights
        .iter()
        .enumerate()
        .filter(|(_, w)| {
            let magnitude = f64::from(**w).abs();
            magnitude.is_nan() || magnitude >= WEIGHT_FLOOR
        })
        .map(|(k, w)| (k, *w))
        .collect();
    if active.is_empty() {
        out.fill(0);
        return Ok(());
    }
    let is_unit = |w: f32| (f64::from(w) - 1.0).abs() < WEIGHT_FLOOR;
    // Several basis tensors: add them in float32 in order, then round once, as torch does.
    let mut sum: Option<Vec<f32>> = None;
    for (k, w) in active {
        let mut basis = aligned_zeroes(numel as usize * 4);
        decode_basis_into(
            archive,
            entry,
            k,
            &layer_shape,
            OutDtype::Float32,
            options.workers,
            &mut basis,
        )?;
        let values: Vec<f32> = view_ref::<f32>(&basis).to_vec();
        let term = if is_unit(w) {
            values
        } else {
            values.iter().map(|b| w * b).collect()
        };
        sum = Some(match sum {
            None => term,
            Some(acc) => acc.iter().zip(&term).map(|(a, t)| a + t).collect(),
        });
    }
    let values = sum.unwrap_or_default();
    with_element!(options.dtype, E => store_cast::<E>(&values, out));
    Ok(())
}

/// The one basis tensor a weight vector amounts to, when it holds a single weight of one
/// with every other weight negligible: what decodes directly, and the trajectory member
/// that is a page tensor of its own.
fn only_unit_basis(weights: &[f32]) -> Option<usize> {
    // The thresholds compare Python floats, so they are applied in double precision.
    let mut active = weights.iter().enumerate().filter(|(_, w)| {
        let magnitude = f64::from(**w).abs();
        magnitude.is_nan() || magnitude >= WEIGHT_FLOOR
    });
    let (k, w) = active.next()?;
    if active.next().is_some() {
        return None;
    }
    ((f64::from(*w) - 1.0).abs() < WEIGHT_FLOOR).then_some(k)
}

/// Basis tensor `k` of a trajectory, as `dtype` elements at the start of `out`.
fn decode_basis_into(
    archive: &Archive,
    entry: &Entry,
    k: usize,
    layer_shape: &[u64],
    dtype: OutDtype,
    workers: usize,
    out: &mut [u8],
) -> Result<()> {
    match entry.codec.as_str() {
        "hybrid" => {
            // A basis tensor is page-coded: the sub-codec's blob, under the basis's prefix.
            let sub_codec = entry
                .meta
                .get("sub_codec")
                .and_then(Value::as_str)
                .unwrap_or("quantile_curve");
            let sub_meta = entry
                .meta
                .get("sub_metas")
                .and_then(Value::as_array)
                .and_then(|m| m.get(k))
                .ok_or_else(|| {
                    Error::Format(format!(
                        "trajectory {:?} has no meta for basis {k}",
                        entry.name
                    ))
                })?;
            let blob = Blob {
                entry,
                prefix: &format!("basis_{k}."),
                meta: sub_meta,
                shape: layer_shape,
                codec: sub_codec,
            };
            decode_blob_into(archive, &blob, &DecodeOptions { dtype, workers }, out)
        }
        "layer_chebyshev" | "layer_spline" => {
            // A basis tensor stored as plain floats.
            let array = entry.array(&format!("basis_{k}"))?;
            let numel: u64 = layer_shape.iter().product();
            if array.numel() != numel {
                return Err(Error::Format(format!(
                    "basis {k} of {:?} holds {} elements for a layer of {numel}",
                    entry.name,
                    array.numel()
                )));
            }
            let bytes = archive.read_array(array)?;
            let out = output_slice(out, numel, dtype)?;
            match array.dtype()? {
                Dtype::Float16 => with_element!(dtype, E => cast_bytes::<E, F16>(&bytes, out)),
                Dtype::Float32 => with_element!(dtype, E => cast_bytes::<E, f32>(&bytes, out)),
                Dtype::Float64 => with_element!(dtype, E => cast_bytes::<E, f64>(&bytes, out)),
                other => {
                    return Err(Error::Unsupported(format!(
                        "a basis tensor stored as {}",
                        other.name()
                    )));
                }
            }
            Ok(())
        }
        other => Err(Error::Unsupported(format!(
            "the {other:?} trajectory codec"
        ))),
    }
}

fn decode_blob_into(
    archive: &Archive,
    blob: &Blob,
    options: &DecodeOptions,
    out: &mut [u8],
) -> Result<()> {
    match blob.codec {
        "passthrough" => decode_passthrough_into(archive, blob, options.dtype, out),
        "spline_quantile" | "quantile_curve" => decode_pages(archive, blob, options, out),
        other => Err(Error::Unsupported(format!("the {other:?} codec"))),
    }
}

/// A tensor stored as plain floats: read it and round to the output dtype at `out`.
fn decode_passthrough_into(
    archive: &Archive,
    blob: &Blob,
    dtype: OutDtype,
    buffer: &mut [u8],
) -> Result<()> {
    let array = blob.array("weights")?;
    let numel = blob.numel();
    if array.numel() != numel {
        return Err(Error::Format(format!(
            "{:?} stores {} elements for a tensor of {numel}",
            blob.entry.name,
            array.numel()
        )));
    }
    let bytes = archive.read_array(array)?;
    let out = output_slice(buffer, numel, dtype)?;
    match array.dtype()? {
        Dtype::Float16 => with_element!(dtype, E => cast_bytes::<E, F16>(&bytes, out)),
        Dtype::Float32 => with_element!(dtype, E => cast_bytes::<E, f32>(&bytes, out)),
        Dtype::Float64 => with_element!(dtype, E => cast_bytes::<E, f64>(&bytes, out)),
        other => {
            return Err(Error::Unsupported(format!(
                "a passthrough tensor stored as {}",
                other.name()
            )));
        }
    }
    Ok(())
}

/// The geometry of a page-coded blob, from its meta and shape.
struct PageMeta {
    bits: u32,
    page_size: usize,
    num_pages: usize,
    numel: u64,
}

fn page_meta(blob: &Blob) -> Result<PageMeta> {
    let name = &blob.entry.name;
    let bits = meta_u64(blob.meta, "bits", name)?;
    if !(1..=8).contains(&bits) {
        return Err(Error::Format(format!(
            "entry {name:?} stores {bits} bits per coordinate"
        )));
    }
    let page_size = meta_u64(blob.meta, "page_size", name)? as usize;
    let num_pages = meta_u64(blob.meta, "num_pages", name)? as usize;
    let numel = blob.numel();
    if (num_pages as u64).saturating_mul(page_size as u64) < numel {
        return Err(Error::Format(format!(
            "entry {name:?} has {num_pages} pages of {page_size}, too few for {numel} elements"
        )));
    }
    Ok(PageMeta {
        bits: bits as u32,
        page_size,
        num_pages,
        numel,
    })
}

/// Decode the pages of a page-coded blob into the start of `buffer`.
fn decode_pages(
    archive: &Archive,
    blob: &Blob,
    options: &DecodeOptions,
    buffer: &mut [u8],
) -> Result<()> {
    let meta = page_meta(blob)?;
    let out = output_slice(buffer, meta.numel, options.dtype)?;
    if meta.num_pages == 0 || meta.page_size == 0 {
        return Ok(());
    }
    let name = &blob.entry.name;
    let num_levels = 1usize << meta.bits;
    let (curve, params, packed) = match blob.codec {
        "spline_quantile" => {
            let x_knots = read_f32_array(archive, blob.array("x_knots")?)?;
            let spline = PageCurve::new(&x_knots, num_levels)?;
            // The knot values in `y_knots`, or the curve record standing in their place:
            // the record's pages' knots, expanded once to the array it replaces.
            let params = match crate::pages::page_curves(
                blob.entry,
                blob.prefix,
                blob.meta,
                name,
                meta.num_pages,
                spline.knots(),
            )? {
                PageCurves::Knots(y_knots) => Params::Array(y_knots),
                PageCurves::Record(record) => Params::Knots(crate::pages::expand_knots(
                    archive,
                    &record,
                    meta.num_pages,
                )?),
            };
            (
                LevelCurve::Spline(spline),
                params,
                blob.array("packed_idx")?,
            )
        }
        _ => (
            LevelCurve::chebyshev(num_levels),
            Params::Array(blob.array("coeffs")?.clone()),
            blob.array("packed_idx")?,
        ),
    };
    let per_page = match &params {
        Params::Array(array) => match array.shape.as_slice() {
            [pages, per_page] if *pages as usize == meta.num_pages => *per_page as usize,
            _ => {
                return Err(Error::Format(format!(
                    "entry {name:?} stores curve parameters of shape {:?} for {} pages",
                    array.shape, meta.num_pages
                )));
            }
        },
        // A record's knots are eight to a page: the expansion stands for exactly them,
        // and the record was read against a curve of that many knots.
        Params::Knots(_) => 8,
    };
    if let LevelCurve::Spline(curve) = &curve
        && per_page != curve.knots()
    {
        return Err(Error::Format(format!(
            "entry {name:?} stores {per_page} knot values per page on a curve of {} knots",
            curve.knots()
        )));
    }
    if packed.dtype()? != Dtype::Uint8 {
        return Err(Error::Format(format!(
            "entry {name:?} stores coordinates that are not bytes"
        )));
    }
    let params_dtype = params.dtype()?;
    if !params_dtype.is_float() {
        return Err(Error::Unsupported(format!(
            "curve parameters stored as {}",
            params_dtype.name()
        )));
    }
    let params_needed = (meta.num_pages * per_page) as u64 * params_dtype.size() as u64;
    if params.length() < params_needed {
        return Err(Error::Format(format!(
            "entry {name:?} stores too few curve parameters"
        )));
    }
    let packed_needed = bits::packed_len(meta.num_pages * meta.page_size, meta.bits) as u64;
    if packed.length < packed_needed {
        return Err(Error::Format(format!(
            "entry {name:?} stores {} bytes of coordinates, fewer than the {packed_needed} its pages need",
            packed.length
        )));
    }
    let source = PageSource {
        curve,
        params,
        packed,
        per_page,
    };
    with_element!(options.dtype, E => decode_page_tensor::<E>(archive, &source, &meta, options.workers, out))
}

/// Where a page-coded blob keeps its pages: the curve its levels come from, the two
/// payload sources, and how many curve parameters one page stores.
struct PageSource<'a> {
    curve: LevelCurve,
    params: Params,
    packed: &'a ArrayInfo,
    per_page: usize,
}

/// Decode the pages of one blob into `out`, in chunks spread over the workers.
fn decode_page_tensor<E: Element>(
    archive: &Archive,
    source: &PageSource,
    meta: &PageMeta,
    workers: usize,
    out: &mut [u8],
) -> Result<()> {
    let PageSource {
        curve,
        params,
        packed,
        per_page,
    } = source;
    let per_page = *per_page;
    let param_dtype = params.dtype()?;
    let param_size = param_dtype.size();
    let bits_per_page = meta.page_size * meta.bits as usize;
    // A chunk can be read on its own only where the pages fill whole bytes; otherwise
    // (a page smaller than a byte holds) the whole coordinate stream is read at once.
    let byte_aligned = bits_per_page.is_multiple_of(8);
    // A page's coordinates can be read straight out of the chunk's stream only when the
    // vector path takes them; otherwise they are unpacked first, one to a byte.
    let lookup = if byte_aligned {
        Lookup::for_page(meta.bits, std::mem::size_of::<E>())
    } else {
        Lookup::Scalar
    };
    let chunk_pages = if byte_aligned {
        CHUNK_PAGES
    } else {
        meta.num_pages
    };
    let ranges = parallel::chunk_ranges(meta.num_pages, chunk_pages);
    let element_size = E::DTYPE.size();
    // Each chunk fills its own run of pages, so equal slices of the output line up with them.
    let chunk_bytes = chunk_pages * meta.page_size * element_size;
    let chunks: Vec<Chunk<'_>> = ranges
        .into_iter()
        .zip(out.chunks_mut(chunk_bytes))
        .map(|(pages, out)| Chunk { pages, out })
        .collect();
    let new_scratch = || PageScratch::<E> {
        params_bytes: aligned_zeroes(0),
        params_f32: Vec::new(),
        packed: aligned_zeroes(0),
        fields: aligned_zeroes(0),
        work: vec![0.0; curve.work_len()],
        levels: vec![0.0; curve.num_levels()],
        table: vec![E::from_f32(0.0); curve.num_levels()],
    };
    parallel::run(
        chunks,
        workers,
        new_scratch,
        |chunk, scratch: &mut PageScratch<E>| {
            let count = chunk.pages.len();
            if byte_aligned {
                resize_zeroed(&mut scratch.packed, count * bits_per_page / 8);
                let skip = (chunk.pages.start * bits_per_page / 8) as u64;
                archive.read_slice(packed, skip, &mut scratch.packed)?;
                if lookup == Lookup::Scalar {
                    resize_zeroed(&mut scratch.fields, count * meta.page_size);
                    bits::unpack_into(&scratch.packed, meta.bits, &mut scratch.fields)?;
                }
            } else {
                resize_zeroed(&mut scratch.packed, packed_needed_bytes(meta, packed));
                archive.read_slice(packed, 0, &mut scratch.packed)?;
                resize_zeroed(&mut scratch.fields, meta.page_size);
            }
            resize_zeroed(&mut scratch.params_bytes, count * per_page * param_size);
            let skip = (chunk.pages.start * per_page * param_size) as u64;
            params.read_slice(archive, skip, &mut scratch.params_bytes)?;
            scratch.params_f32.clear();
            match param_dtype {
                Dtype::Float16 => {
                    extend_as_f32::<F16>(&scratch.params_bytes, &mut scratch.params_f32)
                }
                Dtype::Float32 => {
                    extend_as_f32::<f32>(&scratch.params_bytes, &mut scratch.params_f32)
                }
                Dtype::Float64 => {
                    extend_as_f32::<f64>(&scratch.params_bytes, &mut scratch.params_f32)
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "curve parameters stored as {}",
                        other.name()
                    )));
                }
            }
            let out = view_mut::<E>(chunk.out);
            // A coordinate beyond the curve's levels is folded back, so a corrupt byte can
            // only pick a wrong level, never read outside the table.
            let mask = curve.num_levels() - 1;
            for (local, page) in chunk.pages.clone().enumerate() {
                let row = &scratch.params_f32[local * per_page..][..per_page];
                curve.level_values(row, &mut scratch.work, &mut scratch.levels)?;
                for (slot, value) in scratch.table.iter_mut().zip(&scratch.levels) {
                    *slot = E::from_f32(*value);
                }
                let base = (page - chunk.pages.start) * meta.page_size;
                let take = meta
                    .page_size
                    .min(meta.numel as usize - page * meta.page_size);
                let slots = &mut out[base..base + take];
                // SAFETY: `Lookup::for_page` names a vector path only for a CPU with its
                // instructions and an element of two bytes, and the chunk's stream holds
                // every page's bytes from the page's first.
                if unsafe {
                    lookup.gather16(
                        &scratch.table,
                        curve.num_levels(),
                        meta.bits,
                        &scratch.packed[local * bits_per_page / 8..],
                        slots,
                    )
                } {
                    continue;
                }
                // Byte-aligned chunks were unpacked as a whole; otherwise one page at a time.
                let indices: &[u8] = if byte_aligned {
                    &scratch.fields[local * meta.page_size..][..meta.page_size]
                } else {
                    bits::unpack_range(
                        &scratch.packed,
                        page * meta.page_size,
                        meta.page_size,
                        meta.bits,
                        &mut scratch.fields,
                    )?;
                    &scratch.fields[..meta.page_size]
                };
                for (slot, &index) in slots.iter_mut().zip(indices) {
                    *slot = scratch.table[(index as usize) & mask];
                }
            }
            Ok(())
        },
    )
}

/// The bytes of a blob's whole coordinate stream, as far as its pages reach.
fn packed_needed_bytes(meta: &PageMeta, packed: &ArrayInfo) -> usize {
    bits::packed_len(meta.num_pages * meta.page_size, meta.bits).min(packed.length as usize)
}

/// Resize a buffer, keeping every byte it gains zeroed.
fn resize_zeroed(buffer: &mut Vec<u8>, len: usize) {
    buffer.resize(len, 0);
}

/// A worker's buffers: one chunk of a blob's parameters and coordinates, and the
/// per-page scratch of the curve.
struct PageScratch<E> {
    params_bytes: Vec<u8>,
    params_f32: Vec<f32>,
    /// The chunk's coordinates, packed as stored and unpacked one per element.
    packed: Vec<u8>,
    fields: Vec<u8>,
    work: Vec<f32>,
    levels: Vec<f32>,
    table: Vec<E>,
}

fn read_f32_array(archive: &Archive, array: &ArrayInfo) -> Result<Vec<f32>> {
    let bytes = archive.read_array(array)?;
    let mut values = Vec::with_capacity(array.numel() as usize);
    match array.dtype()? {
        Dtype::Float16 => extend_as_f32::<F16>(&bytes, &mut values),
        Dtype::Float32 => extend_as_f32::<f32>(&bytes, &mut values),
        Dtype::Float64 => extend_as_f32::<f64>(&bytes, &mut values),
        other => {
            return Err(Error::Unsupported(format!(
                "a curve's knots stored as {}",
                other.name()
            )));
        }
    }
    Ok(values)
}

/// Append the float32 reading of the values stored in `bytes`.
fn extend_as_f32<S: Element>(bytes: &[u8], out: &mut Vec<f32>) {
    out.extend(view_ref::<S>(bytes).iter().map(|s| S::to_f32(*s)));
}

/// Store each float32 of `values` as an `E` at the start of `out`.
fn store_cast<E: Element>(values: &[f32], out: &mut [u8]) {
    for (slot, value) in view_mut::<E>(out).iter_mut().zip(values) {
        *slot = E::from_f32(*value);
    }
}

/// Round the values stored in `bytes` to `E`, as `.to(dtype)` does.
fn cast_bytes<E: Element, S: Element>(bytes: &[u8], out: &mut [u8]) {
    for (slot, value) in view_mut::<E>(out).iter_mut().zip(view_ref::<S>(bytes)) {
        *slot = E::from_f64(S::to_f64(*value));
    }
}
