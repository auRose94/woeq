//! A matrix-vector product from an archive's pages, on the device.

use std::fmt;
use std::mem::size_of;
use std::ptr::{null_mut, write};
use std::slice;
use std::time::Instant;

use crate::dtype::OutDtype;
use crate::error::{Error, Result};
use crate::pages::{PageSet, PageTensor};
use crate::spline::PageCurve;

use super::device::{DeviceMemory, MappedArchive, Shared};
use super::ffi::{self, Curve, Job, PAGES, PUBLISHED, ROWS, TILES};
use super::{MAX_KNOTS, MAX_LEVELS, TILE_RUNS};

/// One tensor's place in the buffers.
struct Placed {
    packed: *const u8,
    knots: *const u16,
    /// Offsets into the inputs and the outputs, in floats.
    input: i64,
    output: i64,
    numel: i64,
    cols: i64,
    rows: i64,
    pages: i64,
    /// Runs of [TILE_RUNS] runs of rows, what the tiled kernel's blocks count.
    tiles: i64,
}

/// The widths of page the kernel for runs of rows is compiled for; `kernels.hip` has the
/// same numbers.
const TILE_BITS: [u32; 4] = [3, 4, 5, 6];
/// The lengths of run, in rows, that kernel is compiled for; `kernels.hip` has the same.
const TILE_STEPS: [u64; 2] = [1, 2];

/// Which of the product kernels a launch takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// One block a row, whatever its pages.
    Generic,
    /// One block a row, for the published pages.
    Published,
    /// One block a run of [TILE_RUNS] runs of rows, for one width of page and length of run.
    Tiled,
}

impl Kernel {
    fn mode(self) -> i32 {
        match self {
            Kernel::Generic => ROWS,
            Kernel::Published => PUBLISHED,
            Kernel::Tiled => TILES,
        }
    }

    /// Whether [Matmul::multiply] gives the tensor this kernel. A tensor goes to one of them.
    fn takes(self, tensor: &PageTensor) -> bool {
        match self {
            Kernel::Generic => !tensor.published() && !tensor.tiled(),
            Kernel::Tiled => tensor.tiled(),
            Kernel::Published => tensor.published() && !tensor.tiled(),
        }
    }
}

/// What the jobs of a launch cover: the blocks each kernel takes.
struct Counts {
    pages: i64,
    rows: i64,
    tiles: i64,
}

/// A matrix-vector product from the pages of an archive's tensors, on the device.
///
/// The archive is read where [MappedArchive] holds it. Each tensor's input lives in memory
/// the device reads in place, its output in the device's own memory.
/// The levels are the CPU decoder's bits; each thread adds its products in a fixed order,
/// so an output is the same bits for the same input.
pub struct Matmul<'a> {
    set: &'a PageSet,
    placed: Vec<Placed>,
    inputs: Shared,
    outputs: DeviceMemory,
    /// The dense decode's buffer, of `dense_bytes`.
    dense: DeviceMemory,
    dense_bytes: usize,
    /// The curves' arrays, then their table at `table_at`.
    curves: Shared,
    table_at: usize,
    jobs: Shared,
    page_prefix: Shared,
    row_prefix: Shared,
    tile_prefix: Shared,
}

impl fmt::Debug for Matmul<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matmul")
            .field("tensors", &self.placed.len())
            .finish()
    }
}

impl<'a> Matmul<'a> {
    /// Places every tensor of the set over the archive's payload, which starts at
    /// `payload_start` in the mapped file.
    pub fn new(
        archive: &'a MappedArchive,
        set: &'a PageSet,
        payload_start: u64,
    ) -> Result<Matmul<'a>> {
        for tensor in &set.tensors {
            let curve = &set.curves[tensor.curve];
            if curve.knots() > MAX_KNOTS || curve.num_levels() > MAX_LEVELS {
                return Err(Error::Unsupported(format!(
                    "{} on the GPU: a curve of {} knots and {} levels, where the kernels take at most {MAX_KNOTS} and {MAX_LEVELS}",
                    tensor.name,
                    curve.knots(),
                    curve.num_levels()
                )));
            }
        }
        let base = unsafe { archive.base().add(payload_start as usize) };
        let mut placed = Vec::with_capacity(set.tensors.len());
        let (mut input, mut output) = (0i64, 0i64);
        for tensor in &set.tensors {
            placed.push(Placed {
                packed: unsafe { base.add(tensor.packed_idx.offset as usize) },
                knots: unsafe { base.add(tensor.y_knots.offset as usize) }.cast::<u16>(),
                input,
                output,
                numel: tensor.numel() as i64,
                cols: tensor.cols() as i64,
                rows: tensor.rows() as i64,
                pages: tensor.num_pages as i64,
                tiles: tensor
                    .run_rows()
                    .map_or(0, |step| (tensor.rows() / step).div_ceil(TILE_RUNS) as i64),
            });
            // Every input starts on sixteen bytes, for the published kernel's vector loads.
            input += tensor.cols().div_ceil(4) as i64 * 4;
            output += tensor.rows() as i64;
        }

        let float_count: usize = set
            .curves
            .iter()
            .map(|c| c.gaps().len() + 2 * c.tangent_weights().0.len() + 4 * c.num_levels())
            .sum();
        let int_count: usize = set.curves.iter().map(PageCurve::num_levels).sum();
        // The table of curves follows its arrays, on an eight-byte boundary.
        let table_at = ((float_count + int_count) * size_of::<f32>()).div_ceil(8) * 8;
        let mut curves = Shared::new(
            table_at + set.curves.len() * size_of::<Curve>() + 64,
            "allocating the curves",
        )?;
        // Where each curve's parts are, in floats and in ints.
        let mut layout = Vec::with_capacity(set.curves.len());
        {
            // The floats through the slice, the ints after them through the raw pointer.
            let host = curves.host;
            let values = curves.f32s(float_count);
            let intervals = unsafe {
                slice::from_raw_parts_mut(host.cast::<i32>().add(float_count), int_count)
            };
            let (mut f, mut i) = (0usize, 0usize);
            for curve in &set.curves {
                let (w1, w2) = curve.tangent_weights();
                let gaps_at = f;
                values[f..][..curve.gaps().len()].copy_from_slice(curve.gaps());
                f += curve.gaps().len();
                let w1_at = f;
                values[f..][..w1.len()].copy_from_slice(w1);
                f += w1.len();
                let w2_at = f;
                values[f..][..w2.len()].copy_from_slice(w2);
                f += w2.len();
                let basis_at = f;
                for level in 0..curve.num_levels() {
                    values[f..][..4].copy_from_slice(&curve.level_basis(level).1);
                    intervals[i + level] = curve.level_basis(level).0 as i32;
                    f += 4;
                }
                i += curve.num_levels();
                layout.push((gaps_at, w1_at, w2_at, basis_at, i - curve.num_levels()));
            }
        }
        for (index, (gaps, w1, w2, basis, interval)) in layout.into_iter().enumerate() {
            let floats = |at: usize| unsafe { curves.dev.cast::<f32>().add(at) };
            let levels = set.curves[index].num_levels();
            unsafe {
                write(
                    curves
                        .host
                        .cast::<u8>()
                        .add(table_at)
                        .cast::<Curve>()
                        .add(index),
                    Curve {
                        knots: set.curves[index].knots() as i32,
                        levels: levels as i32,
                        gaps: floats(gaps),
                        w1: floats(w1),
                        w2: floats(w2),
                        basis: floats(basis),
                        interval: curves.dev.cast::<i32>().add(float_count + interval),
                    },
                );
            }
        }

        Ok(Matmul {
            placed,
            inputs: Shared::new(
                input as usize * size_of::<f32>() + 64,
                "allocating the inputs",
            )?,
            outputs: DeviceMemory::new(
                output as usize * size_of::<f32>() + 64,
                "allocating the outputs",
            )?,
            dense: DeviceMemory::new(64, "allocating the decode's buffer")?,
            dense_bytes: 64,
            table_at,
            curves,
            jobs: Shared::new(
                set.tensors.len() * size_of::<Job>() + 64,
                "allocating the jobs",
            )?,
            page_prefix: Shared::new(
                (set.tensors.len() + 1) * size_of::<i64>() + 64,
                "allocating the page counts",
            )?,
            row_prefix: Shared::new(
                (set.tensors.len() + 1) * size_of::<i64>() + 64,
                "allocating the row counts",
            )?,
            tile_prefix: Shared::new(
                (set.tensors.len() + 1) * size_of::<i64>() + 64,
                "allocating the counts of runs",
            )?,
            set,
        })
    }

    /// The tensors placed, as the set lists them.
    pub fn tensors(&self) -> &[PageTensor] {
        &self.set.tensors
    }

    /// Writes the input of tensor `index`: one value for each of its columns.
    ///
    /// Panics when there is no such tensor or the values do not number its columns.
    pub fn set_input(&mut self, index: usize, values: &[f32]) {
        let placed = &self.placed[index];
        let cols = placed.cols as usize;
        assert!(
            values.len() == cols,
            "{cols} values make an input, not {}",
            values.len()
        );
        let at = placed.input as usize;
        self.inputs.f32s(at + cols)[at..].copy_from_slice(values);
    }

    /// Whether [Matmul::multiply] gives the tensor this kernel.
    fn takes(&self, kernel: Kernel, index: u32) -> bool {
        kernel.takes(&self.set.tensors[index as usize])
    }

    /// `y = W x` for each tensor of `indices`, its levels rounded to `dtype`, and waits for
    /// the device. Returns the seconds the launches took. Every output is overwritten.
    /// A tensor goes to one of three kernels: the generic one, the published one, or the one
    /// for runs of rows, which takes a width of page and a length of run at a time.
    pub fn multiply(&mut self, indices: &[u32], dtype: OutDtype) -> Result<f64> {
        let mut seconds = 0.0;
        for kernel in [Kernel::Generic, Kernel::Published] {
            let group: Vec<u32> = indices
                .iter()
                .copied()
                .filter(|&i| self.takes(kernel, i))
                .collect();
            seconds += self.multiply_with(&group, dtype, kernel)?;
        }
        for bits in TILE_BITS {
            for step in TILE_STEPS {
                let of_kind = |i: u32| {
                    let t = &self.set.tensors[i as usize];
                    t.bits == bits && t.run_rows() == Some(step)
                };
                let group: Vec<u32> = indices
                    .iter()
                    .copied()
                    .filter(|&i| self.takes(Kernel::Tiled, i) && of_kind(i))
                    .collect();
                seconds += self.multiply_with(&group, dtype, Kernel::Tiled)?;
            }
        }
        Ok(seconds)
    }

    /// The outputs of tensor `index` from the last [Matmul::multiply]: one value a row.
    pub fn output(&self, index: usize) -> Result<Vec<f32>> {
        let placed = &self.placed[index];
        self.outputs
            .download_f32s(placed.output as usize, placed.rows as usize)
    }

    /// The outputs of tensor `index` set to a value no product gives, for a check: a kernel
    /// that leaves a row unwritten then cannot pass for one that wrote it.
    pub(crate) fn poison_output(&mut self, index: usize) -> Result<()> {
        let placed = &self.placed[index];
        self.outputs
            .poison_f32s(placed.output as usize, placed.rows as usize)
    }

    /// The curve tensor `index` is evaluated on.
    pub(crate) fn curve(&self, index: usize) -> &'a PageCurve {
        &self.set.curves[self.set.tensors[index].curve]
    }

    /// [Matmul::multiply] with one kernel for all of `indices`. The check, which compares the
    /// kernels, gives each its own tensors.
    pub(crate) fn multiply_with(
        &mut self,
        indices: &[u32],
        dtype: OutDtype,
        kernel: Kernel,
    ) -> Result<f64> {
        if indices.is_empty() {
            return Ok(0.0);
        }
        if kernel == Kernel::Tiled {
            let kind = |i: u32| {
                let t = &self.set.tensors[i as usize];
                (t.bits, t.run_rows())
            };
            if indices
                .iter()
                .any(|&i| !self.set.tensors[i as usize].tiled())
            {
                return Err(Error::Gpu(
                    "launch the kernel for runs of rows over a tensor whose rows it does not take"
                        .into(),
                ));
            }
            let first = kind(indices[0]);
            if indices.iter().any(|&i| kind(i) != first) {
                return Err(Error::Gpu(format!(
                    "launch the kernel for runs of rows over pages of {} bits in runs of {:?}, \
                     with pages or runs of other kinds",
                    first.0, first.1
                )));
            }
        }
        let round_mode = ffi::round_mode(dtype)?;
        let counts = self.place(indices, round_mode, null_mut());
        let (prefix, blocks) = match kernel {
            Kernel::Tiled => (&self.tile_prefix, counts.tiles),
            _ => (&self.row_prefix, counts.rows),
        };
        let started = Instant::now();
        ffi::check(
            unsafe {
                ffi::wq_run(
                    self.jobs.dev.cast::<Job>(),
                    prefix.dev.cast::<i64>(),
                    indices.len() as i32,
                    blocks,
                    kernel.mode(),
                )
            },
            "launching the product",
        )?;
        ffi::check(unsafe { ffi::wq_sync() }, "waiting for the product")?;
        Ok(started.elapsed().as_secs_f64())
    }

    /// Tensor `index` decoded on the device: its weights as float32, the levels rounded
    /// to `dtype` first, as the CPU decoder rounds them.
    pub fn decode(&mut self, index: usize, dtype: OutDtype) -> Result<Vec<f32>> {
        let numel = self.placed[index].numel as usize;
        let bytes = numel * size_of::<f32>() + 64;
        if self.dense_bytes < bytes {
            self.dense = DeviceMemory::new(bytes, "allocating the decode's buffer")?;
            self.dense_bytes = bytes;
        }
        let round_mode = ffi::round_mode(dtype)?;
        let counts = self.place(
            &[index as u32],
            round_mode,
            self.dense.pointer.cast::<f32>(),
        );
        ffi::check(
            unsafe {
                ffi::wq_run(
                    self.jobs.dev.cast::<Job>(),
                    self.page_prefix.dev.cast::<i64>(),
                    1,
                    counts.pages,
                    PAGES,
                )
            },
            "launching the decode",
        )?;
        ffi::check(unsafe { ffi::wq_sync() }, "waiting for the decode")?;
        self.dense.download_f32s(0, numel)
    }

    /// The sixteen levels the published kernel builds for page `page` of tensor `index`.
    pub(crate) fn table(&mut self, index: usize, page: usize) -> Result<Vec<f32>> {
        self.place(&[index as u32], 0, null_mut());
        ffi::check(
            unsafe {
                ffi::wq_table(
                    self.jobs.dev.cast::<Job>(),
                    page as i64,
                    self.dense.pointer.cast::<f32>(),
                )
            },
            "launching the table",
        )?;
        ffi::check(unsafe { ffi::wq_sync() }, "waiting for the table")?;
        self.dense.download_f32s(0, 16)
    }

    /// The device's table of curves.
    fn curve_table(&self) -> *const Curve {
        unsafe { self.curves.dev.cast::<u8>().add(self.table_at) }.cast()
    }

    /// The jobs of `indices` at the start of the job buffers, with the block count before
    /// each for every kernel; `dense` is where a decode writes.
    fn place(&mut self, indices: &[u32], round_mode: i32, dense: *mut f32) -> Counts {
        // The three count buffers side by side, borrowed one field at a time.
        let curve_table = self.curve_table();
        let (pages_at, rows_at, tiles_at) = (
            &mut self.page_prefix,
            &mut self.row_prefix,
            &mut self.tile_prefix,
        );
        let page_prefix = pages_at.i64s(indices.len() + 1);
        let row_prefix = rows_at.i64s(indices.len() + 1);
        let tile_prefix = tiles_at.i64s(indices.len() + 1);
        let (mut pages, mut rows, mut tiles) = (0i64, 0i64, 0i64);
        for (i, &index) in indices.iter().enumerate() {
            let tensor = &self.set.tensors[index as usize];
            let placed = &self.placed[index as usize];
            let floats = |at: i64| unsafe { self.inputs.dev.cast::<f32>().add(at as usize) };
            unsafe {
                write(
                    self.jobs.host.cast::<Job>().add(i),
                    Job {
                        packed: placed.packed,
                        knots: placed.knots,
                        x: floats(placed.input),
                        y: self
                            .outputs
                            .pointer
                            .cast::<f32>()
                            .add(placed.output as usize),
                        dense,
                        numel: placed.numel,
                        cols: placed.cols,
                        pages: placed.pages,
                        bits: tensor.bits as i32,
                        page_size: tensor.page_size as i32,
                        round_mode,
                        row_step: tensor.run_rows().unwrap_or(1) as i32,
                        curve: curve_table.add(tensor.curve),
                    },
                );
            }
            page_prefix[i] = pages;
            row_prefix[i] = rows;
            tile_prefix[i] = tiles;
            pages += placed.pages;
            rows += placed.rows;
            tiles += placed.tiles;
        }
        page_prefix[indices.len()] = pages;
        row_prefix[indices.len()] = rows;
        tile_prefix[indices.len()] = tiles;
        Counts { pages, rows, tiles }
    }
}
