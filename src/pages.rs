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

    /// Whether the kernel that takes several rows at a time may take the tensor on top of
    /// [published](Self::published): every row is a whole number of pages, so rows can be
    /// walked together.
    pub fn whole_pages(&self) -> bool {
        self.published() && self.cols().is_multiple_of(self.page_size as u64)
    }
}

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
