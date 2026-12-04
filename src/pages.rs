//! The page-coded tensors of an archive and where their pages lie, for a backend that
//! reads the pages where they are instead of decoding them on a CPU: the packed coordinates
//! and the knot values of each, and the curves they are evaluated on. [decode::page_tensors]
//! lists them; the arithmetic that turns a page into weights stays in [spline].

use std::fmt;

use crate::container::{Archive, ArrayInfo};
use crate::error::Result;
use crate::spline::PageCurve;

/// Every tensor the archive stores as `spline_quantile` pages, with the curve each is
/// evaluated on: a standalone entry, or a trajectory member that is one basis tensor of
/// its own. Other codecs are left out.
pub fn page_tensors(archive: &Archive) -> Result<PageSet> {
    crate::decode::page_tensors(archive)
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
    /// Knot values of every page, `[pages, knots]` of float16.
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

    /// The bytes a pass over its pages reads: the coordinates and the knot values.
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

#[cfg(test)]
mod tests {
    use super::{ArrayInfo, PageTensor};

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
}

impl fmt::Debug for PageSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageSet")
            .field("tensors", &self.tensors)
            .field("curves", &self.curves.len())
            .finish()
    }
}

impl PageSet {
    /// The index of the tensor of that name.
    pub fn tensor(&self, name: &str) -> Option<usize> {
        self.tensors.iter().position(|t| t.name == name)
    }
}
