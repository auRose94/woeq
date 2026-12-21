//! The page-coded tensors of an archive and where their pages lie, for a backend that
//! reads the pages where they are instead of decoding them on a CPU: the packed coordinates
//! and the knot values of each (or the page curve records in their place, which
//! [crate::record] expands), and the curves they are evaluated on. The listing itself is
//! [decode::page_tensors]'s, which reads record tensors too; what stands where `y_knots`
//! would is [PageRecord] here, with the expansion to the knots it stands for that the CPU
//! decode reads a tensor through, once a blob, and [PageSet::records] holds every record
//! for the backends that read it in place.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;

use crate::container::{Archive, ArrayInfo, Entry};
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::spline::PageCurve;
use crate::tensor::view_ref;

/// Every tensor the archive stores as `spline_quantile` pages, with the curve each is
/// evaluated on: a standalone entry, or a trajectory member that is one basis tensor of
/// its own. Other codecs are left out. One listing serves the CPU decode and the GPU
/// path: the decoder's, which reads record tensors too.
pub fn page_tensors(archive: &Archive) -> Result<PageSet> {
    crate::decode::page_tensors(archive)
}

/// The record a blob keeps its curves as: its layout's numbers and the three arrays that
/// lie in `y_knots`' place, as the container stores them. The listing and the CPU decode
/// both read a blob's record through this, and the GPU path takes the arrays from the
/// set's [PageSet::records].
pub(crate) fn record_of(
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

/// The curves of a page-coded blob, as its meta and arrays keep them: the float16 knot
/// values of `y_knots`, or, when the meta carries `curve_record`, the page curve record
/// standing in their place. `knots` is what the blob's curve holds, which a record needs
/// eight of.
pub(crate) fn page_curves(
    entry: &Entry,
    prefix: &str,
    meta: &Value,
    name: &str,
    num_pages: usize,
    knots: usize,
) -> Result<PageCurves> {
    match curve_record_width(meta, name)? {
        None => {
            let array = entry.array(&format!("{prefix}y_knots"))?;
            if array.shape.as_slice() != [num_pages as u64, knots as u64] {
                return Err(Error::Format(format!(
                    "{name:?} stores knot values of shape {:?} for {num_pages} pages of {knots} knots",
                    array.shape
                )));
            }
            if array.dtype()? != Dtype::Float16 {
                return Err(Error::Unsupported(format!(
                    "knot values stored as {}",
                    array.dtype()?.name()
                )));
            }
            Ok(PageCurves::Knots(array.clone()))
        }
        Some(width) => Ok(PageCurves::Record(record_of(
            entry, prefix, name, width, num_pages, knots,
        )?)),
    }
}

/// What stands where `y_knots` would in a page-coded blob: the float16 knot values as the
/// archive stores them, or a page curve record in their place.
#[derive(Clone, Debug)]
pub(crate) enum PageCurves {
    /// The blob's `[pages, knots]` of float16 knot values.
    Knots(ArrayInfo),
    /// The record's layout and the three arrays in `y_knots`' place.
    Record(PageRecord),
}

/// The record width a blob's meta asks for, when its curves are records: the key is in
/// the meta only when the encoder wrote one, and a null there is no record either, as
/// waeq's loader reads it. A width the format does not name is refused, so a broken
/// meta surfaces as an error rather than a blob that reads as something else.
fn curve_record_width(meta: &Value, name: &str) -> Result<Option<u64>> {
    let Some(value) = meta.get("curve_record").filter(|width| !width.is_null()) else {
        return Ok(None);
    };
    let Some(width) = value.as_u64().filter(|&width| width > 0) else {
        return Err(Error::Format(format!(
            "{name:?} keeps a curve_record that is not a width: {value}"
        )));
    };
    Ok(Some(width))
}

/// The knots a record's pages get, expanded once: float16 bit patterns one row a page, in
/// the page's order — the bytes of the `y_knots` array the record stands for. The CPU
/// decode reads them where it reads any knot values; the GPU kernels expand a page's
/// record in the kernel instead, and materialise nothing.
pub(crate) fn expand_knots(
    archive: &Archive,
    record: &PageRecord,
    num_pages: usize,
) -> Result<Vec<u8>> {
    let stream = archive.read_array(&record.knot_records)?;
    let templates = archive.read_array(&record.curve_templates)?;
    let steps = archive.read_array(&record.curve_steps)?;
    let knots = crate::record::knot_bits(
        &stream,
        num_pages,
        view_ref::<i16>(&templates),
        &steps,
        record.layout(),
    )?;
    let mut bytes = Vec::with_capacity(num_pages * 16);
    for page in &knots {
        for value in page {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// Where a page-coded blob's curve parameters are read from in a decode: the array as the
/// archive stores it (`y_knots`, or `coeffs`), or a curve record expanded once to the
/// float16 knot values it stands for, read from memory instead of the archive.
pub(crate) enum Params {
    Array(ArrayInfo),
    /// The record's knots, float16 bit patterns one row a page: the bytes of the
    /// `y_knots` array the record replaces.
    Knots(Vec<u8>),
}

impl Params {
    /// The dtype the parameters are stored as: the array's, or float16, the expanded
    /// knots being the float16 values `y_knots` would have kept.
    pub(crate) fn dtype(&self) -> Result<Dtype> {
        match self {
            Params::Array(array) => array.dtype(),
            Params::Knots(_) => Ok(Dtype::Float16),
        }
    }

    /// The bytes the parameters fill.
    pub(crate) fn length(&self) -> u64 {
        match self {
            Params::Array(array) => array.length,
            Params::Knots(bytes) => bytes.len() as u64,
        }
    }

    /// Read `buffer.len()` bytes of the parameters, starting `skip` bytes into them.
    pub(crate) fn read_slice(&self, archive: &Archive, skip: u64, buffer: &mut [u8]) -> Result<()> {
        match self {
            Params::Array(array) => archive.read_slice(array, skip, buffer),
            Params::Knots(bytes) => {
                let skip = skip as usize;
                let end = skip.saturating_add(buffer.len());
                let Some(chunk) = bytes.get(skip..end) else {
                    return Err(Error::Format(format!(
                        "a read of bytes {skip}..{end} reaches past the {} bytes of an array",
                        bytes.len()
                    )));
                };
                buffer.copy_from_slice(chunk);
                Ok(())
            }
        }
    }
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
    /// The record's layout, as [crate::record] reads one.
    pub fn layout(&self) -> crate::record::Layout {
        crate::record::Layout {
            width: self.width,
            curves: self.curves,
            inner_bits: self.inner_bits,
        }
    }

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
    /// what its empty `y_knots` stands for, and what a backend that reads the pages where
    /// they lie builds a page's knots from.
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
