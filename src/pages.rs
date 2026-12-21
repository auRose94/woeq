//! The page-coded tensors of an archive and where their pages lie, for a backend that
//! reads the pages where they are instead of decoding them on a CPU: the packed coordinates
//! and the knot values of each (or the page curve records in their place, which
//! [crate::record] expands), and the curves they are evaluated on. [decode::page_tensors]
//! lists the archives of today; the record-aware listing below stands in for it until the
//! CPU decoder reads records and takes it over.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;

use crate::container::{Archive, ArrayInfo, Entry, meta_f64_list, meta_u64};
use crate::convert::F16;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::spline::PageCurve;
use crate::tensor::view_ref;
use crate::trajectory::{WEIGHT_FLOOR, basis_weights_at_x, member_depth};

/// Every tensor the archive stores as `spline_quantile` pages, with the curve each is
/// evaluated on: a standalone entry, or a trajectory member that is one basis tensor of
/// its own. Other codecs are left out.
pub fn page_tensors(archive: &Archive) -> Result<PageSet> {
    // decode.rs's listing asks every blob for `y_knots`, which a record tensor does not
    // have: until its listing reads records (it waits on the CPU decoder's), this one
    // lists the archive itself when anything in it keeps its curves as records, and hands
    // it the archives that hold none.
    if !has_curve_record(archive) {
        return crate::decode::page_tensors(archive);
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
                add_blob(
                    archive,
                    &Blob {
                        entry,
                        meta,
                        shape: &shape,
                        prefix: format!("basis_{k}."),
                        name,
                    },
                    &mut set,
                    &mut curves_seen,
                )?;
            }
        } else if entry.codec == "spline_quantile" {
            add_blob(
                archive,
                &Blob {
                    entry,
                    meta: &entry.meta,
                    shape: &entry.shape,
                    prefix: String::new(),
                    name: &entry.name,
                },
                &mut set,
                &mut curves_seen,
            )?;
        }
    }
    Ok(set)
}

/// Whether anything in the archive keeps its curves as records: a standalone blob's meta,
/// or the meta of a basis tensor of its trajectories.
fn has_curve_record(archive: &Archive) -> bool {
    let of = |meta: &Value| meta.get("curve_record").is_some_and(|v| !v.is_null());
    archive.manifest().entries.iter().any(|entry| {
        of(&entry.meta)
            || entry
                .meta
                .get("sub_metas")
                .and_then(Value::as_array)
                .is_some_and(|metas| metas.iter().any(of))
    })
}

/// One blob as the listing sees it: a standalone tensor, or one basis tensor of a
/// trajectory, whose arrays carry a prefix and whose meta is its own.
struct Blob<'a> {
    entry: &'a Entry,
    meta: &'a Value,
    shape: &'a [u64],
    prefix: String,
    name: &'a str,
}

impl Blob<'_> {
    /// The blob's array of that name, under its prefix.
    fn array(&self, name: &str) -> Result<&ArrayInfo> {
        self.entry.array(&format!("{}{}", self.prefix, name))
    }
}

fn add_blob(
    archive: &Archive,
    blob: &Blob,
    set: &mut PageSet,
    curves_seen: &mut Vec<(usize, Vec<f32>)>,
) -> Result<()> {
    let name = blob.name;
    // The geometry, as decode.rs's page_meta reads it.
    let bits = meta_u64(blob.meta, "bits", name)?;
    if !(1..=8).contains(&bits) {
        return Err(Error::Format(format!(
            "entry {name:?} stores {bits} bits per coordinate"
        )));
    }
    let page_size = meta_u64(blob.meta, "page_size", name)? as usize;
    let num_pages = meta_u64(blob.meta, "num_pages", name)? as usize;
    let numel: u64 = blob.shape.iter().product();
    if (num_pages as u64).saturating_mul(page_size as u64) < numel {
        return Err(Error::Format(format!(
            "entry {name:?} has {num_pages} pages of {page_size}, too few for {numel} elements"
        )));
    }
    // A tensor of no pages holds nothing to read; the decoder leaves it empty too.
    if num_pages == 0 || page_size == 0 {
        return Ok(());
    }
    let x_knots = f32s_of(archive, blob.array("x_knots")?)?;
    // One curve per list of knots and count of levels: the levels are the width's.
    let levels = 1usize << bits;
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
    let packed_idx = blob.array("packed_idx")?.clone();
    if packed_idx.dtype()? != Dtype::Uint8 {
        return Err(Error::Format(format!(
            "{name:?} stores coordinates that are not bytes"
        )));
    }
    // The curves: float16 knot values in `y_knots`, or a page curve record in its place.
    let record = blob
        .meta
        .get("curve_record")
        .map(|value| {
            let Some(width) = value.as_u64().filter(|&w| w > 0) else {
                return Err(Error::Format(format!(
                    "{name:?} keeps a curve_record that is not a width: {value}"
                )));
            };
            record_of(blob.entry, &blob.prefix, name, width, num_pages, knots)
        })
        .transpose()?;
    let y_knots = match &record {
        Some(record) => {
            set.records.insert(name.to_string(), record.clone());
            // No knot values of its own: [PageSet::record] holds what the knots come from.
            ArrayInfo {
                offset: 0,
                length: 0,
                shape: Vec::new(),
                dtype: "uint8".into(),
            }
        }
        None => {
            let y_knots = blob.array("y_knots")?.clone();
            if y_knots.shape.as_slice() != [num_pages as u64, knots as u64] {
                return Err(Error::Format(format!(
                    "{name:?} stores knot values of shape {:?} for {num_pages} pages of {knots} knots",
                    y_knots.shape
                )));
            }
            if y_knots.dtype()? != Dtype::Float16 {
                return Err(Error::Unsupported(format!(
                    "knot values stored as {}",
                    y_knots.dtype()?.name()
                )));
            }
            y_knots
        }
    };
    set.tensors.push(PageTensor {
        name: name.to_string(),
        shape: blob.shape.to_vec(),
        bits: bits as u32,
        page_size,
        num_pages,
        knots,
        curve,
        y_knots,
        packed_idx,
    });
    Ok(())
}

/// The record a blob keeps its curves as: its layout's numbers and the three arrays that
/// lie in `y_knots`' place, as the container stores them.
fn record_of(
    entry: &Entry,
    prefix: &str,
    name: &str,
    width: u64,
    num_pages: usize,
    knots: usize,
) -> Result<PageRecord> {
    let Some(layout) = crate::record::Layout::of(width) else {
        return Err(Error::Unsupported(format!(
            "{name:?} keeps curve_record {width}, which is not one of 67, 73 and 35"
        )));
    };
    // The record exists only for a page of eight knots: the fit that writes one gives eight.
    if knots != 8 {
        return Err(Error::Format(format!(
            "{name:?} keeps its curves as records on a curve of {knots} knots, and a record needs eight"
        )));
    }
    let array = |name: &str| entry.array(&format!("{prefix}{name}")).cloned();
    let knot_records = array("knot_records")?;
    let curve_templates = array("curve_templates")?;
    let curve_steps = array("curve_steps")?;
    if knot_records.dtype()? != Dtype::Uint8 {
        return Err(Error::Format(format!(
            "{name:?} stores knot records that are not bytes"
        )));
    }
    let stream = crate::record::stream_bytes(num_pages, layout.width);
    if knot_records.shape.as_slice() != [stream as u64] {
        return Err(Error::Format(format!(
            "{name:?} stores {} bytes of knot records for {num_pages} pages of {} bits, where their stream is {stream}",
            knot_records.shape.first().copied().unwrap_or(0),
            layout.width
        )));
    }
    if curve_templates.dtype()? != Dtype::Int16
        || curve_templates.shape.as_slice() != [u64::from(layout.curves), 6]
    {
        return Err(Error::Format(format!(
            "{name:?} stores curve templates of shape {:?} as {}, where a {}-bit record keeps {} curves of six int16 knots",
            curve_templates.shape, curve_templates.dtype, layout.width, layout.curves
        )));
    }
    if curve_steps.dtype()? != Dtype::Uint8 || curve_steps.shape.as_slice() != [6] {
        return Err(Error::Format(format!(
            "{name:?} stores curve steps of shape {:?} as {}, where a record keeps six uint8 steps",
            curve_steps.shape, curve_steps.dtype
        )));
    }
    Ok(PageRecord {
        width: layout.width,
        curves: layout.curves,
        inner_bits: layout.inner_bits,
        knot_records,
        curve_templates,
        curve_steps,
    })
}

/// The float32 reading of a stored array of floats, as decode.rs reads a curve's knot
/// positions; waits for decode.rs to take the listing over, and this with it.
fn f32s_of(archive: &Archive, array: &ArrayInfo) -> Result<Vec<f32>> {
    let bytes = archive.read_array(array)?;
    let mut values = Vec::with_capacity(array.numel() as usize);
    match array.dtype()? {
        Dtype::Float16 => values.extend(view_ref::<F16>(&bytes).iter().map(|v| v.to_f32())),
        Dtype::Float32 => values.extend(view_ref::<f32>(&bytes).iter().copied()),
        Dtype::Float64 => values.extend(view_ref::<f64>(&bytes).iter().map(|v| *v as f32)),
        other => {
            return Err(Error::Unsupported(format!(
                "a curve's knots stored as {}",
                other.name()
            )));
        }
    }
    Ok(values)
}

/// The shape of one member of a trajectory, as decode.rs reads it.
fn layer_shape(entry: &Entry) -> Result<Vec<u64>> {
    Ok(meta_f64_list(&entry.meta, "layer_shape", &entry.name)?
        .into_iter()
        .map(|d| d as u64)
        .collect())
}

/// The one basis tensor a weight vector amounts to, when it holds a single weight of one
/// with every other weight negligible: the trajectory member that is a page tensor of its
/// own, as decode.rs decides it. The thresholds compare Python floats, so they are applied
/// in double precision.
fn only_unit_basis(weights: &[f32]) -> Option<usize> {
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

/// One tensor stored as `spline_quantile` pages: a standalone entry, or a trajectory member
/// that is one basis tensor of its own. The arrays are where they lie in the archive's
/// payload, at `payload_start + offset`.
#[derive(Clone, Debug)]
pub struct PageTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub bits: u32,
    pub page_size: usize,
    pub num_pages: usize,
    /// Knots on every page's curve.
    pub knots: usize,
    /// The tensor's curve in the set's.
    pub curve: usize,
    /// Knot values of every page, `[pages, knots]` of float16. Empty when the tensor keeps
    /// its curves as records: [PageSet::record] then holds what the knots come from.
    pub y_knots: ArrayInfo,
    /// The packed coordinates: `bits` bits an element in a little-endian bitstream.
    pub packed_idx: ArrayInfo,
}

impl PageTensor {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    /// The length of the last dimension: what a product with a vector runs along.
    pub fn cols(&self) -> u64 {
        self.shape.last().copied().unwrap_or(1)
    }

    /// Everything before the columns, folded together.
    pub fn rows(&self) -> u64 {
        self.numel() / self.cols().max(1)
    }

    /// The bytes of the tensor's own arrays that a pass over its pages reads: the packed
    /// coordinates and, when the curves are knot values, those. A record tensor's curves
    /// lie in its set's [PageRecord]; [PageSet::bytes] counts them with these.
    pub fn bytes(&self) -> u64 {
        crate::bits::packed_len(self.num_pages * self.page_size, self.bits) as u64
            + self.y_knots.length
    }

    /// Whether the kernel written for the published pages may take the tensor: eight knots,
    /// sixteen levels, pages of 512 elements of 4 bits, and rows that line up with eight.
    pub fn published(&self) -> bool {
        self.bits == 4 && self.page_size == 512 && self.knots == 8 && self.cols().is_multiple_of(8)
    }

    /// Whether the kernel that takes several rows at a time may take the tensor: pages of a
    /// width it is compiled for (3 to 6 bits) on eight knots and of 512 elements, rows a
    /// multiple of eight elements, and rows that fill the runs it takes, one or two, which
    /// then fill whole pages.
    pub fn tiled(&self) -> bool {
        self.run_rows().is_some_and(|step| {
            (3..=6).contains(&self.bits)
                && self.page_size == 512
                && self.knots == 8
                && self.cols().is_multiple_of(PER_THREAD)
                && step * self.cols() >= self.page_size as u64
                && self.rows().is_multiple_of(step)
        })
    }

    /// The rows a run of the kernel that takes several rows at a time takes over the tensor,
    /// when its rows fill whole pages that way: one, when every row is a whole number of
    /// pages; two, when a row ends half a page in and the next completes the page. None when
    /// no run of either does; `kernels.hip` reads it from the job.
    pub fn run_rows(&self) -> Option<u64> {
        let page = self.page_size as u64;
        match self.cols() % page.max(1) {
            0 => Some(1),
            rest if rest == page / 2 => Some(2),
            _ => None,
        }
    }
}

/// Where a tensor that keeps its curves as page records has them: the record's layout, and
/// the three arrays that lie in `y_knots`' place, as the container stores them. The format
/// is waeq's `docs/curve-records.md`; [crate::record] expands a record to its knots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageRecord {
    /// Bits a page's record: 67, 73 or 35.
    pub width: u32,
    /// The curves of the tensor's table, six inner knots each.
    pub curves: u32,
    /// Bits of an inner knot's difference from its curve.
    pub inner_bits: u32,
    /// One record a page, bit-packed, the first page's at the first bit.
    pub knot_records: ArrayInfo,
    /// int16, `[curves, 6]`: each curve's six inner knots, in steps of 2^-s_k of the
    /// page's maximum.
    pub curve_templates: ArrayInfo,
    /// uint8, `[6]`: the step exponent s_k of each inner knot.
    pub curve_steps: ArrayInfo,
}

impl PageRecord {
    /// The bytes the tensor's curves take: the records' stream and the two tables.
    pub fn bytes(&self) -> u64 {
        self.knot_records.length + self.curve_templates.length + self.curve_steps.length
    }
}

/// The runs a block of the kernel that takes several rows at a time takes; a run is what
/// [PageTensor::run_rows] gives. `kernels.hip` has the same number.
pub const TILE_RUNS: u64 = 8;
/// The elements a thread of the kernels takes of a page, which is why rows have to be a
/// multiple of them for the tables to be shared; `kernels.hip` has the same number.
pub const PER_THREAD: u64 = 8;

/// Every page-coded tensor of an archive with the curves its pages are evaluated on.
#[derive(Default)]
pub struct PageSet {
    pub tensors: Vec<PageTensor>,
    /// Each distinct list of knots once; a tensor's `curve` indexes it.
    pub curves: Vec<PageCurve>,
    /// The page curve record of every tensor that keeps its curves as one, by its name:
    /// what its empty `y_knots` stands for. The decoder's own listing fills nothing here,
    /// for it lists only the archives that hold no record.
    pub records: BTreeMap<String, PageRecord>,
}

impl fmt::Debug for PageSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageSet")
            .field("tensors", &self.tensors.len())
            .field("curves", &self.curves.len())
            .field("records", &self.records.len())
            .finish()
    }
}

impl PageSet {
    /// The index of the tensor of that name.
    pub fn tensor(&self, name: &str) -> Option<usize> {
        self.tensors.iter().position(|t| t.name == name)
    }

    /// The page curve record of the tensor at `index`, when its curves are records.
    pub fn record(&self, index: usize) -> Option<&PageRecord> {
        self.records.get(&self.tensors.get(index)?.name)
    }

    /// The bytes a pass over the tensor at `index` reads: its packed coordinates and
    /// curves — the knot values, or a tensor's records with their tables.
    pub fn bytes(&self, index: usize) -> u64 {
        self.tensors[index].bytes() + self.record(index).map_or(0, PageRecord::bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{ArrayInfo, PageRecord, PageTensor};

    /// A tensor of `shape` on pages of `bits` bits, of 512 elements on eight knots.
    fn tensor(shape: &[u64], bits: u32) -> PageTensor {
        let array = ArrayInfo {
            offset: 0,
            length: 0,
            shape: Vec::new(),
            dtype: "uint8".into(),
        };
        PageTensor {
            name: "t".into(),
            shape: shape.to_vec(),
            bits,
            page_size: 512,
            num_pages: 0,
            knots: 8,
            curve: 0,
            y_knots: array.clone(),
            packed_idx: array,
        }
    }

    #[test]
    fn the_rows_a_run_takes() {
        let cases: [(&[u64], Option<u64>); 7] = [
            (&[1536, 1536], Some(1)),
            (&[1536, 8960], Some(2)),
            (&[16, 1280], Some(2)),
            (&[16, 1088], None),
            (&[512, 520], None),
            (&[5, 1025], None),
            (&[3, 4], None),
        ];
        for (shape, step) in cases {
            assert_eq!(tensor(shape, 6).run_rows(), step, "{shape:?}");
        }
        let mut pageless = tensor(&[16, 1536], 6);
        pageless.page_size = 0;
        assert_eq!(pageless.run_rows(), Some(1));
    }

    #[test]
    fn the_tensors_the_tiled_kernel_takes() {
        assert!(tensor(&[1536, 8960], 6).tiled());
        assert!(tensor(&[20, 768], 4).tiled());
        assert!(tensor(&[16, 256], 6).tiled());
        assert!(tensor(&[8, 512], 3).tiled());
        // Nine rows of two and a half pages: the last one ends in a page nothing completes.
        assert!(!tensor(&[9, 1280], 4).tiled());
        // A run two rows shorter than a page.
        assert!(!tensor(&[16, 128], 6).tiled());
        // A row that is not a multiple of eight elements, and a width beyond the kernel.
        assert!(!tensor(&[16, 8961], 6).tiled());
        assert!(!tensor(&[16, 1536], 7).tiled());
        assert!(!tensor(&[16, 1536], 2).tiled());
        let mut narrow = tensor(&[16, 1536], 4);
        narrow.page_size = 256;
        assert!(!narrow.tiled());
    }

    #[test]
    fn the_bytes_a_pass_reads_and_the_record_of_a_set() {
        let mut packed = tensor(&[16, 512], 4);
        packed.num_pages = 16;
        packed.packed_idx.length = 4096;
        packed.y_knots.length = 256;
        assert_eq!(packed.bytes(), 4096 + 256);
        // A record tensor's curves are its records and their tables, and they sit in the
        // set's, under the tensor's name.
        let record = PageRecord {
            width: 67,
            curves: 64,
            inner_bits: 6,
            knot_records: ArrayInfo {
                offset: 0,
                length: 134,
                shape: vec![134],
                dtype: "uint8".into(),
            },
            curve_templates: ArrayInfo {
                offset: 0,
                length: 768,
                shape: vec![64, 6],
                dtype: "int16".into(),
            },
            curve_steps: ArrayInfo {
                offset: 0,
                length: 6,
                shape: vec![6],
                dtype: "uint8".into(),
            },
        };
        let mut set = super::PageSet {
            records: [("t".to_string(), record.clone())].into_iter().collect(),
            ..super::PageSet::default()
        };
        set.tensors = vec![packed];
        assert_eq!(set.record(0), Some(&record));
        assert_eq!(set.record(0).map(|r| r.width), Some(67));
        assert_eq!(set.record(0).unwrap().bytes(), 134 + 768 + 6);
        assert_eq!(set.tensors[0].bytes(), 4096 + 256);
    }
}
