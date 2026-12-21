//! A matrix-vector product from an archive's pages, on the device.

use std::fmt;
use std::mem::size_of;
use std::ptr::{null_mut, write};
use std::slice;
use std::time::Instant;

use crate::dtype::OutDtype;
use crate::error::{Error, Result};
use crate::pages::{PageRecord, PageSet, PageTensor};
use crate::spline::PageCurve;

use super::device::{DeviceMemory, MappedArchive, Shared};
use super::ffi::{self, Curve, Job, PAGES, PUBLISHED, ROWS, ROWS_BATCH, TILES, TILES_BATCH};
use super::{COLUMNS, MAX_KNOTS, MAX_LEVELS, TILE_RUNS};

/// The blocks a compute unit a launch for a batch is aimed at until [Matmul::set_batch_aim]
/// says otherwise.
const DEFAULT_BATCH_AIM: usize = 24;

/// How far apart, in values, the inputs of two tensors may lie and still go into the device's
/// memory in one copy: what lies between them is copied as it is, which is what the device
/// has, a few of a layer's projections wide.
const STAGE_GAP: usize = 16 * 1024;

/// The copies that carry `spans`, each where a written input lies and where it ends, in the
/// order they lie: two less than `gap` apart go into one copy, with what lies between them.
pub(crate) fn staged_runs(spans: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &(from, to) in spans {
        match runs.last_mut() {
            Some(last) if from.saturating_sub(last.1) <= gap => last.1 = to,
            _ => runs.push((from, to)),
        }
    }
    runs
}

/// The tiles of [COLUMNS] inputs a block of the kernels for a batch takes, so that a launch
/// has blocks enough: whole tiles, spread over blocks enough to be `aimed` of them, and never
/// more tiles a block than the `tiles` of the batch.
///
/// One block walking a batch's tiles one after another left a wide tensor's launch short of
/// blocks: a prompt's 128 inputs were 32 tiles inside each of the 96 blocks of a [1536, 8960]
/// tensor, 192 waves on a device whose 80 SIMDs run four of that kernel each, and a block a
/// tile made that product a third faster. A narrow tensor's tile is three pages of work, and
/// there a block a tile made the rest two fifths slower. So a launch is aimed at blocks
/// enough to fill the device three times over, eight blocks a compute unit as HIP counts them
/// being what four waves a SIMD hold.
pub(crate) fn tiles_a_block(blocks: u64, tiles: u64, aimed: usize) -> u64 {
    let aimed = aimed.max(1) as u64;
    tiles.min((blocks * tiles).div_ceil(aimed)).max(1)
}

/// One tensor's place in the buffers.
struct Placed {
    packed: *const u8,
    knots: *const u16,
    /// The tensor's curve records and their tables, when its curves are records; null
    /// otherwise, and the numbers under it 0.
    records: *const u8,
    templates: *const i16,
    steps: *const u8,
    rec_bits: i32,
    curve_bits: i32,
    inner_bits: i32,
    /// Offsets into the inputs and the outputs, in floats.
    input: i64,
    output: i64,
    /// Where its inputs of a batch start, in floats for each input: the padded columns of the
    /// tensors before it.
    unit: i64,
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

/// Launches whose jobs may be on the device at once, a slot of the job buffers each: a
/// kernel the device has not come to yet still finds its jobs when the host has gone on.
const SLOTS: usize = 64;
/// How long a wait looks for its flag before it asks the runtime, whose wait reports a fault.
const FLAG_SECONDS: f64 = 2.0;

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

/// What one launch and one wait cost on a device, in seconds; see [Matmul::latency].
#[derive(Clone, Copy, Debug)]
pub struct Latency {
    /// The host's time in the launch call.
    pub launch: f64,
    /// The host's time waiting afterwards for the whole device.
    pub device: f64,
    /// The host's time waiting afterwards for the stream.
    pub stream: f64,
    /// The host's time until a flag written after the launch reads back.
    pub poll: f64,
}

/// A matrix-vector product from the pages of an archive's tensors, on the device.
///
/// The archive is read where [MappedArchive] holds it. Each tensor's input and output live
/// in host memory the device reaches in place.
/// The levels are the CPU decoder's bits; each thread adds its products in a fixed order,
/// so an output is the same bits for the same input.
///
/// For several inputs at once, a batch, there are [Matmul::set_inputs] and
/// [Matmul::multiply_batch]: every input's product is the same bits as that input's product
/// alone, and a page's table and a thread's decoded weights serve them all.
pub struct Matmul<'a> {
    set: &'a PageSet,
    placed: Vec<Placed>,
    /// Every tensor's input, at its offset, in the device's own memory: the kernels read it
    /// faster there than in host memory mapped for them, as a batch's inputs.
    inputs: DeviceMemory,
    /// The same inputs in pinned host memory, where [Matmul::set_input] writes them, and
    /// whether each tensor's were written since the launch copied them.
    staging: Shared,
    dirty: Vec<bool>,
    /// Copies of inputs made on the stream and not waited for.
    copying: usize,
    /// In host memory too, where the kernels write it: the host reads an output where it
    /// lies, with no copy.
    outputs: Shared,
    /// The inputs of the last batch, each tensor's at its unit times the batch, in the
    /// device's own memory; and the outputs of its last launch, in host memory, where the
    /// host reads them where they lie. Of `batch_inputs_floats` and `batch_outputs_floats`.
    batch_inputs: DeviceMemory,
    batch_outputs: Shared,
    batch_inputs_floats: usize,
    batch_outputs_floats: usize,
    /// The blocks a launch for a batch is aimed at, which decides how many tiles a block of
    /// it takes; [Matmul::set_batch_aim] sets it.
    batch_aim: usize,
    /// The inputs a batch holds, 0 before any, and the batch each tensor's inputs were set
    /// for, 0 when none that hold.
    batch: usize,
    set_for: Vec<usize>,
    /// The values from one input's outputs of the last batch's launch to the next's.
    batch_stride: usize,
    /// The dense decode's buffer, of `dense_bytes`.
    dense: DeviceMemory,
    dense_bytes: usize,
    /// The curves' arrays, then their table at `table_at`.
    curves: Shared,
    table_at: usize,
    /// The jobs of a launch: `SLOTS` slots of `slot_jobs`.
    jobs: Shared,
    slot_jobs: usize,
    /// The counts before each job of a launch, for the three kernels: `SLOTS` slots of
    /// `slot_prefix` each.
    page_prefix: Shared,
    row_prefix: Shared,
    tile_prefix: Shared,
    slot_prefix: usize,
    /// The slot the next launch fills, and how many launches since the last wait hold one.
    next_slot: usize,
    queued: usize,
    /// Where a wait's flag is written, and the value the last wait asked for.
    flag: Shared,
    mark: u32,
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
            // A record is written only for a page of eight knots, which is what the kernels'
            // exchange over the eight lanes of a group asks of it.
            if set.records.contains_key(&tensor.name) && curve.knots() != 8 {
                return Err(Error::Unsupported(format!(
                    "{} on the GPU: its curves are records, and a record needs a curve of eight knots",
                    tensor.name
                )));
            }
        }
        let base = unsafe { archive.base().add(payload_start as usize) };
        let mut placed = Vec::with_capacity(set.tensors.len());
        let (mut input, mut output, mut unit) = (0i64, 0i64, 0i64);
        for (index, tensor) in set.tensors.iter().enumerate() {
            // The curve records and their tables, when the curves are records; the knot
            // values are float16 as they lie otherwise.
            let (knots, records, templates, steps, rec_bits, curve_bits, inner_bits) =
                match set.record(index) {
                    Some(record) => (
                        std::ptr::null::<u16>(),
                        unsafe { base.add(record.knot_records.offset as usize) },
                        unsafe { base.add(record.curve_templates.offset as usize) }.cast::<i16>(),
                        unsafe { base.add(record.curve_steps.offset as usize) },
                        record.width as i32,
                        (record.width - 25 - 6 * record.inner_bits) as i32,
                        record.inner_bits as i32,
                    ),
                    None => (
                        unsafe { base.add(tensor.y_knots.offset as usize) }.cast::<u16>(),
                        std::ptr::null::<u8>(),
                        std::ptr::null::<i16>(),
                        std::ptr::null::<u8>(),
                        0,
                        0,
                        0,
                    ),
                };
            placed.push(Placed {
                packed: unsafe { base.add(tensor.packed_idx.offset as usize) },
                knots,
                records,
                templates,
                steps,
                rec_bits,
                curve_bits,
                inner_bits,
                input,
                output,
                unit,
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
            unit += tensor.cols().div_ceil(4) as i64 * 4;
            output += tensor.rows() as i64;
        }

        let tensors = set.tensors.len();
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

        let flag = Shared::new(64, "allocating the flag")?;
        // Zero, a value no wait asks for.
        unsafe { *flag.host.cast::<u32>() = 0 };
        Ok(Matmul {
            placed,
            inputs: DeviceMemory::new(
                input as usize * size_of::<f32>() + 64,
                "allocating the inputs",
            )?,
            staging: Shared::new(
                input as usize * size_of::<f32>() + 64,
                "allocating the staging of the inputs",
            )?,
            outputs: Shared::new(
                output as usize * size_of::<f32>() + 64,
                "allocating the outputs",
            )?,
            batch_inputs: DeviceMemory::new(64, "allocating the inputs of a batch")?,
            batch_outputs: Shared::new(64, "allocating the outputs of a batch")?,
            batch_inputs_floats: 0,
            batch_outputs_floats: 0,
            batch_aim: DEFAULT_BATCH_AIM * unsafe { ffi::wq_compute_units() }.max(1) as usize,
            dirty: vec![false; tensors],
            copying: 0,
            batch: 0,
            set_for: vec![0; tensors],
            batch_stride: 0,
            dense: DeviceMemory::new(64, "allocating the decode's buffer")?,
            dense_bytes: 64,
            table_at,
            curves,
            jobs: Shared::new(
                SLOTS * tensors * size_of::<Job>() + 64,
                "allocating the jobs",
            )?,
            slot_jobs: tensors,
            page_prefix: Shared::new(
                SLOTS * (tensors + 1) * size_of::<i64>() + 64,
                "allocating the page counts",
            )?,
            row_prefix: Shared::new(
                SLOTS * (tensors + 1) * size_of::<i64>() + 64,
                "allocating the row counts",
            )?,
            tile_prefix: Shared::new(
                SLOTS * (tensors + 1) * size_of::<i64>() + 64,
                "allocating the counts of runs",
            )?,
            slot_prefix: tensors + 1,
            next_slot: 0,
            queued: 0,
            flag,
            mark: 0,
            set,
        })
    }

    /// The tensors placed, as the set lists them.
    pub fn tensors(&self) -> &[PageTensor] {
        &self.set.tensors
    }

    /// Writes the input of tensor `index`: one value for each of its columns. The next launch
    /// that takes the tensor copies it into the device's own memory, as [Matmul::set_inputs]
    /// copies a batch's and for the reason it gives, in one copy with the inputs of the
    /// launch's other tensors that lie near it.
    ///
    /// Waits first for launches made and not waited for, which read the inputs they were
    /// given. Panics when there is no such tensor or the values do not number its columns.
    pub fn set_input(&mut self, index: usize, values: &[f32]) {
        let (cols, at) = (
            self.placed[index].cols as usize,
            self.placed[index].input as usize,
        );
        assert!(
            values.len() == cols,
            "{cols} values make an input, not {}",
            values.len()
        );
        if self.queued > 0 || self.copying > 0 {
            self.wait()
                .expect("waiting for the launches that read the inputs");
        }
        self.staging.f32s_at(at, cols).copy_from_slice(values);
        self.dirty[index] = true;
    }

    /// Copies into the device's memory the inputs of the tensors of `indices` written since
    /// the launch that copied them last, left to the stream before them: in the order of
    /// where they lie, and tensors whose inputs lie within [STAGE_GAP] of each other's in one
    /// copy.
    fn upload(&mut self, indices: &[u32]) -> Result<()> {
        let mut written: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| self.dirty[i as usize])
            .map(|i| i as usize)
            .collect();
        written.sort_unstable_by_key(|&i| self.placed[i].input);
        let spans: Vec<(usize, usize)> = written
            .iter()
            .map(|&index| {
                let placed = &self.placed[index];
                (placed.input as usize, (placed.input + placed.cols) as usize)
            })
            .collect();
        for index in written {
            self.dirty[index] = false;
        }
        for (from, to) in staged_runs(&spans, STAGE_GAP) {
            self.inputs
                .upload_f32s_async(from, self.staging.f32s_ref(from, to - from))?;
            self.copying += 1;
        }
        Ok(())
    }

    /// The inputs a batch holds: what [Matmul::set_inputs] last set, 0 before any.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Sets the blocks a launch for a batch is aimed at: 24 a compute unit until set. A
    /// block of the kernels for a batch takes whole tiles of [COLUMNS] inputs, and a launch
    /// spreads its tiles over blocks enough to be this many, and no further.
    pub fn set_batch_aim(&mut self, blocks: usize) {
        self.batch_aim = blocks;
    }

    /// Writes the inputs of tensor `index` for a batch: whole inputs end to end, each one
    /// value for each of the tensor's columns, and their count is the batch.
    ///
    /// They are copied into the device's own memory. The kernels read a page's slice of them
    /// over again for every tile of columns, and read in host memory mapped for the device
    /// they made a launch four to seven times as long as its arithmetic: the 1.5B's 112-token
    /// prompt took 0.98 s against 0.30 s with them in the device's memory, 15 ms of which
    /// are these copies.
    ///
    /// Every tensor's inputs of a batch lie in one buffer: those set for another batch are
    /// left behind, and [Matmul::launch_batch] refuses a tensor whose inputs do not hold.
    /// Waits first for launches made and not waited for. Panics when there is no such tensor,
    /// the values do not number whole inputs, or the device cannot take them.
    pub fn set_inputs(&mut self, index: usize, values: &[f32]) {
        let (cols, unit) = (
            self.placed[index].cols as usize,
            self.placed[index].unit as usize,
        );
        assert!(
            cols > 0 && values.len().is_multiple_of(cols),
            "{cols} values make an input of tensor {index}, not a whole number of {} of them",
            values.len()
        );
        let batch = values.len() / cols;
        assert!(batch > 0, "a batch holds at least one input");
        if self.queued > 0 {
            self.wait()
                .expect("waiting for the launches that read the inputs");
        }
        if batch != self.batch {
            // The buffer is laid out anew: no tensor's inputs hold where they were put.
            self.set_for.fill(0);
            self.batch = batch;
        }
        let floats = self.units() * batch;
        if self.batch_inputs_floats < floats {
            self.batch_inputs = DeviceMemory::new(
                floats * size_of::<f32>() + 64,
                "allocating the inputs of a batch",
            )
            .expect("the inputs of a batch");
            self.batch_inputs_floats = floats;
        }
        let at = unit * batch;
        self.batch_inputs
            .upload_f32s(at, values)
            .expect("uploading the inputs of a batch");
        self.set_for[index] = batch;
    }

    /// The columns of all the tensors, each tensor's rounded up to four: an input of a batch
    /// for each.
    fn units(&self) -> usize {
        self.placed
            .last()
            .map_or(0, |last| (last.unit + (last.cols + 3) / 4 * 4) as usize)
    }

    /// [Matmul::multiply] for the batch whose inputs [Matmul::set_inputs] set: `y = W x` for
    /// each tensor of `indices` and each input of the batch. Every input's product is the same
    /// bits as that input's product alone, read with [Matmul::batch_outputs] where the kernels
    /// wrote it. Returns the seconds the launch and the wait took.
    ///
    /// Two kernels take the tensors, the batch's own: the generic one, one block a row, and
    /// the one for runs of rows, which takes a width of page and a length of run at a time.
    /// The published pages go to the generic one, which takes any pages.
    ///
    /// The inputs and the outputs of a batch are one buffer's: this waits first for the
    /// launches made before it, which read the inputs or wrote the outputs, and
    /// [Matmul::set_inputs] waits for it.
    pub fn multiply_batch(&mut self, indices: &[u32], dtype: OutDtype) -> Result<f64> {
        let started = Instant::now();
        self.launch_batch(indices, dtype)?;
        self.wait()?;
        Ok(started.elapsed().as_secs_f64())
    }

    /// [Matmul::multiply_batch] with one kernel for all of `indices`: the check, which
    /// compares the kernels, gives each its own tensors.
    pub(crate) fn multiply_batch_with(
        &mut self,
        indices: &[u32],
        dtype: OutDtype,
        tiled: bool,
    ) -> Result<()> {
        self.batch_stride = indices
            .iter()
            .map(|&i| self.placed[i as usize].rows as usize)
            .sum();
        self.launch_placed(&self.placed_launch(indices), dtype, tiled)?;
        self.wait()
    }

    /// [Matmul::multiply_batch] without the wait. The inputs and the outputs of a batch are
    /// one buffer's: this waits first for the launches made before it, which read the inputs
    /// or wrote the outputs, and [Matmul::set_inputs] waits for it. It is an error when a
    /// tensor of `indices` has no inputs for the batch.
    pub fn launch_batch(&mut self, indices: &[u32], dtype: OutDtype) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        self.batch_stride = indices
            .iter()
            .map(|&i| self.placed[i as usize].rows as usize)
            .sum();
        // Every tensor writes where it lies in the whole launch, whatever its kernel's group.
        let launch = self.placed_launch(indices);
        for (tiled, group) in self.batch_groups(indices) {
            let group: Vec<(u32, usize)> = launch
                .iter()
                .copied()
                .filter(|(t, _)| group.contains(t))
                .collect();
            self.launch_placed(&group, dtype, tiled)?;
        }
        Ok(())
    }

    /// Each tensor of `indices` with the place [Matmul::batch_places] gives it.
    fn placed_launch(&self, indices: &[u32]) -> Vec<(u32, usize)> {
        indices
            .iter()
            .copied()
            .zip(self.batch_places(indices))
            .collect()
    }

    /// The tensors of `indices` by the kernel that takes them in a batch, empty groups left
    /// out: the generic one with everything the other leaves, then the other's by their width
    /// of page and length of run.
    fn batch_groups(&self, indices: &[u32]) -> Vec<(bool, Vec<u32>)> {
        let of = |predicate: &dyn Fn(u32) -> bool| -> Vec<u32> {
            indices.iter().copied().filter(|&i| predicate(i)).collect()
        };
        let mut groups: Vec<(bool, Vec<u32>)> =
            vec![(false, of(&|i| !self.takes(Kernel::Tiled, i)))];
        for bits in TILE_BITS {
            for step in TILE_STEPS {
                groups.push((
                    true,
                    of(&|i| {
                        let t = &self.set.tensors[i as usize];
                        self.takes(Kernel::Tiled, i) && t.bits == bits && t.run_rows() == Some(step)
                    }),
                ));
            }
        }
        groups.retain(|(_, group)| !group.is_empty());
        groups
    }

    /// The tensors of `launch`, each with its place among an input's outputs, in the next
    /// slot of the ring, launched with the batch's kernel `tiled` names, and not waited for.
    /// Every tensor's inputs must hold for the batch.
    fn launch_placed(
        &mut self,
        launch: &[(u32, usize)],
        dtype: OutDtype,
        tiled: bool,
    ) -> Result<()> {
        if launch.is_empty() {
            return Ok(());
        }
        if tiled {
            let kind = |i: u32| {
                let t = &self.set.tensors[i as usize];
                (t.bits, t.run_rows())
            };
            let first = kind(launch[0].0);
            if launch.iter().any(|&(i, _)| {
                let t = &self.set.tensors[i as usize];
                !t.tiled() || kind(i) != first
            }) {
                return Err(Error::Gpu(format!(
                    "launch the batch's kernel for runs of rows over pages of {} bits in runs of {:?}, \
                     with pages or runs of other kinds",
                    first.0, first.1
                )));
            }
        }
        let batch = self.batch;
        for &(i, _) in launch {
            if batch == 0 || self.set_for[i as usize] != batch {
                return Err(Error::Gpu(format!(
                    "{}: no inputs for a batch of {batch}; set them with set_inputs for the \
                     batch before the launch",
                    self.set.tensors[i as usize].name
                )));
            }
        }
        self.wait()?;
        let floats = self.batch_stride * batch;
        if self.batch_outputs_floats < floats {
            self.batch_outputs = Shared::new(
                floats * size_of::<f32>() + 64,
                "allocating the outputs of a batch",
            )?;
            self.batch_outputs_floats = floats;
        }
        let round_mode = ffi::round_mode(dtype)?;
        let slot = self.slot()?;
        let counts = self.place_batch(slot, launch, round_mode, batch);
        let (prefix, blocks, mode) = if tiled {
            (&self.tile_prefix, counts.tiles, TILES_BATCH)
        } else {
            (&self.row_prefix, counts.rows, ROWS_BATCH)
        };
        let tiles = (batch as u64).div_ceil(COLUMNS as u64);
        let tile_block = tiles_a_block(blocks as u64, tiles, self.batch_aim) as i32;
        let (jobs, prefix) = unsafe {
            (
                self.jobs.dev.cast::<Job>().add(slot * self.slot_jobs),
                prefix.dev.cast::<i64>().add(slot * self.slot_prefix),
            )
        };
        ffi::check(
            unsafe {
                ffi::wq_run_batch(
                    jobs,
                    prefix,
                    launch.len() as i32,
                    blocks,
                    mode,
                    batch as i32,
                    tile_block,
                    self.batch_stride as i64,
                )
            },
            "launching the product of a batch",
        )
    }

    /// The jobs of `launch` in slot `slot` of the job buffers for a batch: each reads its
    /// tensor's inputs of the batch and writes its outputs at its place among an input's, as
    /// [Matmul::batch_places] says; with the block count before each job for every kernel.
    fn place_batch(
        &mut self,
        slot: usize,
        launch: &[(u32, usize)],
        round_mode: i32,
        batch: usize,
    ) -> Counts {
        let jobs = unsafe { self.jobs.host.cast::<Job>().add(slot * self.slot_jobs) };
        let (inputs, outputs) = (self.batch_inputs.pointer, self.batch_outputs.dev);
        for (i, &(index, place)) in launch.iter().enumerate() {
            let mut job = self.job(index, round_mode, null_mut());
            let unit = self.placed[index as usize].unit as usize;
            job.x = unsafe { inputs.cast::<f32>().add(unit * batch) };
            job.y = unsafe { outputs.cast::<f32>().add(place) };
            unsafe { write(jobs.add(i), job) };
        }
        let (pages, rows, tiles) = {
            // The three count buffers side by side, borrowed one field at a time.
            let (at, len) = (slot * self.slot_prefix, launch.len() + 1);
            let (pages_at, rows_at, tiles_at) = (
                &mut self.page_prefix,
                &mut self.row_prefix,
                &mut self.tile_prefix,
            );
            let page_prefix = pages_at.i64s_at(at, len);
            let row_prefix = rows_at.i64s_at(at, len);
            let tile_prefix = tiles_at.i64s_at(at, len);
            let (mut pages, mut rows, mut tiles) = (0i64, 0i64, 0i64);
            for (i, placed) in launch
                .iter()
                .map(|&(index, _)| &self.placed[index as usize])
                .enumerate()
            {
                page_prefix[i] = pages;
                row_prefix[i] = rows;
                tile_prefix[i] = tiles;
                pages += placed.pages;
                rows += placed.rows;
                tiles += placed.tiles;
            }
            page_prefix[launch.len()] = pages;
            row_prefix[launch.len()] = rows;
            tile_prefix[launch.len()] = tiles;
            (pages, rows, tiles)
        };
        Counts { pages, rows, tiles }
    }

    /// Whether [Matmul::multiply] gives the tensor this kernel.
    fn takes(&self, kernel: Kernel, index: u32) -> bool {
        kernel.takes(&self.set.tensors[index as usize])
    }

    /// `y = W x` for each tensor of `indices`, its levels rounded to `dtype`: [Matmul::launch],
    /// then [Matmul::wait]. Returns the seconds the two took. Every output is overwritten.
    /// A tensor goes to one of three kernels: the generic one, the published one, or the one
    /// for runs of rows, which takes a width of page and a length of run at a time.
    pub fn multiply(&mut self, indices: &[u32], dtype: OutDtype) -> Result<f64> {
        let started = Instant::now();
        self.launch(indices, dtype)?;
        self.wait()?;
        Ok(started.elapsed().as_secs_f64())
    }

    /// [Matmul::multiply] without the wait: the launches are made, in the stream's order, and
    /// left to the device. [Matmul::wait] then waits for a whole series of them at once;
    /// [Matmul::output] is ordered after them by the stream, and [Matmul::set_input] waits
    /// for them itself.
    ///
    /// Each launch's jobs wait in their own slot of a ring, so a kernel the device has not
    /// come to yet still finds them when the host has gone on. A launch made while every slot
    /// is taken waits first: a caller that never waits loses the overlap, and nothing else.
    pub fn launch(&mut self, indices: &[u32], dtype: OutDtype) -> Result<()> {
        for (kernel, group) in self.groups(indices) {
            self.launch_with(&group, dtype, kernel)?;
        }
        Ok(())
    }

    /// Queues a launch that does nothing, for a caller measuring what a launch costs by itself.
    pub fn launch_nothing(&mut self) -> Result<()> {
        ffi::check(unsafe { ffi::wq_launch_nothing() }, "launching nothing")
    }

    /// How many launches [Matmul::wait] can leave to the device before one waits for it.
    pub fn queue_depth(&self) -> usize {
        SLOTS
    }

    /// Waits until the device has run every launch so far; at once, when none is outstanding.
    pub fn wait(&mut self) -> Result<()> {
        if self.queued == 0 && self.copying == 0 {
            return Ok(());
        }
        let mark = self.mark()?;
        let flag = self.flag.host.cast::<u32>();
        let started = Instant::now();
        // The host watches for the flag without a call into the runtime, which costs less;
        // a flag long in coming is left to the runtime's own wait, which reports a fault.
        while unsafe { std::ptr::read_volatile(flag) } != mark
            && started.elapsed().as_secs_f64() < FLAG_SECONDS
        {
            std::hint::spin_loop();
        }
        if unsafe { std::ptr::read_volatile(flag) } != mark {
            ffi::check(unsafe { ffi::wq_sync() }, "waiting for the products")?;
        }
        self.queued = 0;
        self.copying = 0;
        Ok(())
    }

    /// Asks the stream for a flag no earlier wait asked for, and returns it.
    fn mark(&mut self) -> Result<u32> {
        self.mark = self.mark % u32::MAX + 1;
        ffi::check(
            unsafe { ffi::wq_mark(self.flag.dev.cast::<u32>(), self.mark) },
            "marking the stream",
        )?;
        Ok(self.mark)
    }

    /// How many launches [Matmul::multiply] makes for `indices`: one a kernel and, for the
    /// kernel for runs of rows, one a width of page and length of run.
    pub fn launches(&self, indices: &[u32]) -> usize {
        self.groups(indices).len()
    }

    /// The tensors of `indices` by the kernel that takes them, empty groups left out.
    fn groups(&self, indices: &[u32]) -> Vec<(Kernel, Vec<u32>)> {
        let of = |predicate: &dyn Fn(u32) -> bool| -> Vec<u32> {
            indices.iter().copied().filter(|&i| predicate(i)).collect()
        };
        let mut groups: Vec<(Kernel, Vec<u32>)> = [Kernel::Generic, Kernel::Published]
            .map(|kernel| (kernel, of(&|i| self.takes(kernel, i))))
            .to_vec();
        for bits in TILE_BITS {
            for step in TILE_STEPS {
                groups.push((
                    Kernel::Tiled,
                    of(&|i| {
                        let t = &self.set.tensors[i as usize];
                        self.takes(Kernel::Tiled, i) && t.bits == bits && t.run_rows() == Some(step)
                    }),
                ));
            }
        }
        groups.retain(|(_, group)| !group.is_empty());
        groups
    }

    /// The outputs of tensor `index` from the last launches waited for, one value a row,
    /// where the kernels wrote them.
    pub fn output(&self, index: usize) -> &[f32] {
        let placed = &self.placed[index];
        self.outputs
            .f32s_ref(placed.output as usize, placed.rows as usize)
    }

    /// Where tensor `index`'s output lies among the outputs, in values. The outputs sit
    /// end to end in the order of the set.
    pub fn output_offset(&self, index: usize) -> usize {
        self.placed[index].output as usize
    }

    /// `len` values of the outputs from value `start`: what a block reads at once whose
    /// tensors lie end to end, their places from [Matmul::output_offset].
    pub fn outputs(&self, start: usize, len: usize) -> &[f32] {
        self.outputs.f32s_ref(start, len)
    }

    /// `len` values of input `at`'s outputs from value `start`: what a block reads at once
    /// whose tensors one launch took, their places from [Matmul::batch_places].
    pub fn batch_outputs(&self, at: usize, start: usize, len: usize) -> &[f32] {
        self.batch_outputs
            .f32s_ref(at * self.batch_stride + start, len)
    }

    /// Where each tensor of `indices` finds its output of every input of a batch, among that
    /// input's outputs of a launch of them together: after the rows of the tensors before it,
    /// in the order given.
    pub fn batch_places(&self, indices: &[u32]) -> Vec<usize> {
        let mut place = 0;
        indices
            .iter()
            .map(|&index| {
                let at = place;
                place += self.placed[index as usize].rows as usize;
                at
            })
            .collect()
    }

    /// Every output of the batch set to a value no product gives, for a check: a kernel that
    /// leaves a row of an input unwritten then cannot pass for one that wrote it.
    pub fn poison_batch_outputs(&mut self) -> Result<()> {
        self.wait()?;
        self.batch_outputs
            .f32s(self.batch_outputs_floats)
            .fill(f32::NAN);
        Ok(())
    }

    /// The outputs of tensor `index` set to a value no product gives, for a check: a kernel
    /// that leaves a row unwritten then cannot pass for one that wrote it.
    pub(crate) fn poison_output(&mut self, index: usize) -> Result<()> {
        self.wait()?;
        let placed = &self.placed[index];
        self.outputs
            .f32s_at(placed.output as usize, placed.rows as usize)
            .fill(f32::NAN);
        Ok(())
    }

    /// The curve tensor `index` is evaluated on.
    pub(crate) fn curve(&self, index: usize) -> &'a PageCurve {
        &self.set.curves[self.set.tensors[index].curve]
    }

    /// The page curve record of tensor `index`, when its curves are records.
    pub(crate) fn record(&self, index: usize) -> Option<&'a PageRecord> {
        self.set.record(index)
    }

    /// [Matmul::launch_with] with one kernel for all of `indices`, then [Matmul::wait]. The
    /// check, which compares the kernels, gives each its own tensors.
    pub(crate) fn multiply_with(
        &mut self,
        indices: &[u32],
        dtype: OutDtype,
        kernel: Kernel,
    ) -> Result<()> {
        self.launch_with(indices, dtype, kernel)?;
        self.wait()
    }

    /// The jobs of `indices` in the next slot of the ring, launched with `kernel` and not
    /// waited for.
    fn launch_with(&mut self, indices: &[u32], dtype: OutDtype, kernel: Kernel) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        // The inputs written since the launch that copied them last, before the kernels.
        self.upload(indices)?;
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
        let slot = self.slot()?;
        let round_mode = ffi::round_mode(dtype)?;
        let counts = self.place(slot, indices, round_mode, null_mut());
        let (prefix, blocks) = match kernel {
            Kernel::Tiled => (&self.tile_prefix, counts.tiles),
            _ => (&self.row_prefix, counts.rows),
        };
        self.run(slot, prefix, indices.len() as i32, blocks, kernel.mode())
    }

    /// The next slot of the ring; when every slot holds a launch the device may still be
    /// reading, that waits first.
    fn slot(&mut self) -> Result<usize> {
        if self.queued == SLOTS {
            self.wait()?;
        }
        let slot = self.next_slot;
        self.next_slot = (slot + 1) % SLOTS;
        self.queued += 1;
        Ok(slot)
    }

    /// One launch of the jobs in `slot`, of kernel `mode`, over `njobs` jobs.
    fn run(&self, slot: usize, prefix: &Shared, njobs: i32, blocks: i64, mode: i32) -> Result<()> {
        let (jobs, prefix) = unsafe {
            (
                self.jobs.dev.cast::<Job>().add(slot * self.slot_jobs),
                prefix.dev.cast::<i64>().add(slot * self.slot_prefix),
            )
        };
        ffi::check(
            unsafe { ffi::wq_run(jobs, prefix, njobs, blocks, mode) },
            "launching the product",
        )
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
        let slot = self.slot()?;
        let counts = self.place(
            slot,
            &[index as u32],
            round_mode,
            self.dense.pointer.cast::<f32>(),
        );
        self.run(slot, &self.page_prefix, 1, counts.pages, PAGES)?;
        self.wait()?;
        self.dense.download_f32s(0, numel)
    }

    /// The sixteen levels the published kernel builds for page `page` of tensor `index`.
    pub(crate) fn table(&mut self, index: usize, page: usize) -> Result<Vec<f32>> {
        let slot = self.slot()?;
        self.place(slot, &[index as u32], 0, null_mut());
        let jobs = unsafe { self.jobs.dev.cast::<Job>().add(slot * self.slot_jobs) };
        ffi::check(
            unsafe { ffi::wq_table(jobs, page as i64, self.dense.pointer.cast::<f32>()) },
            "launching the table",
        )?;
        self.wait()?;
        self.dense.download_f32s(0, 16)
    }

    /// The device's table of curves.
    fn curve_table(&self) -> *const Curve {
        unsafe { self.curves.dev.cast::<u8>().add(self.table_at) }.cast()
    }

    /// What one launch and one wait cost on this device, in seconds, measured on tensor `index`:
    /// the host's time to launch, then to wait for the device, for a stream, and for the flag
    /// [Matmul::wait] watches (medians over `repeats`).
    pub fn latency(&mut self, index: u32, repeats: usize) -> Result<Latency> {
        let round_mode = ffi::round_mode(OutDtype::Float32)?;
        let mut launch = Vec::new();
        let mut device = Vec::new();
        let mut stream = Vec::new();
        let mut poll = Vec::new();
        let flag = self.flag.host.cast::<u32>();
        for _ in 0..repeats {
            let slot = self.slot()?;
            let counts = self.place(slot, &[index], round_mode, null_mut());
            let started = Instant::now();
            self.run(slot, &self.row_prefix, 1, counts.rows, ROWS)?;
            launch.push(started.elapsed().as_secs_f64());
            let waited = Instant::now();
            ffi::check(unsafe { ffi::wq_sync() }, "waiting for the product")?;
            device.push(waited.elapsed().as_secs_f64());
            if device.last().copied().unwrap_or(0.0) > 0.5 {
                return Err(Error::Gpu(
                    "the probe launch ran long: not measuring further".into(),
                ));
            }
        }
        for _ in 0..repeats {
            let slot = self.slot()?;
            let counts = self.place(slot, &[index], round_mode, null_mut());
            self.run(slot, &self.row_prefix, 1, counts.rows, ROWS)?;
            let waited = Instant::now();
            ffi::check(unsafe { ffi::wq_stream_sync() }, "waiting for the stream")?;
            stream.push(waited.elapsed().as_secs_f64());
        }
        for _ in 0..repeats {
            let slot = self.slot()?;
            let counts = self.place(slot, &[index], round_mode, null_mut());
            self.run(slot, &self.row_prefix, 1, counts.rows, ROWS)?;
            let mark = self.mark()?;
            let waited = Instant::now();
            loop {
                if unsafe { std::ptr::read_volatile(flag) } == mark {
                    break;
                }
                if waited.elapsed().as_secs_f64() > FLAG_SECONDS {
                    return Err(Error::Gpu(
                        "the flag never came: not measuring further".into(),
                    ));
                }
            }
            poll.push(waited.elapsed().as_secs_f64());
        }
        let median = |mut values: Vec<f64>| {
            values.sort_by(|a, b| a.total_cmp(b));
            values[values.len() / 2]
        };
        let (launch, device) = (median(launch), median(device));
        Ok(Latency {
            launch,
            device,
            stream: median(stream),
            poll: median(poll),
        })
    }

    /// Tensor `index` as a kernel's job, its product going to its output.
    fn job(&self, index: u32, round_mode: i32, dense: *mut f32) -> Job {
        let tensor = &self.set.tensors[index as usize];
        let placed = &self.placed[index as usize];
        let floats = |at: i64| unsafe { self.inputs.pointer.cast::<f32>().add(at as usize) };
        Job {
            packed: placed.packed,
            knots: placed.knots,
            x: floats(placed.input),
            y: unsafe { self.outputs.dev.cast::<f32>().add(placed.output as usize) },
            dense,
            numel: placed.numel,
            cols: placed.cols,
            pages: placed.pages,
            bits: tensor.bits as i32,
            page_size: tensor.page_size as i32,
            round_mode,
            row_step: tensor.run_rows().unwrap_or(1) as i32,
            curve: unsafe { self.curve_table().add(tensor.curve) },
            records: placed.records,
            templates: placed.templates,
            steps: placed.steps,
            rec_at: 0,
            rec_bits: placed.rec_bits,
            curve_bits: placed.curve_bits,
            inner_bits: placed.inner_bits,
        }
    }

    /// `count` rows of tensor `index` from row `first`, decoded on the device as float32 with
    /// the levels rounded to `dtype` first, as the CPU decoder gives them: a row of a table a
    /// token gathers from, without the table. The tensor's rows must be whole pages.
    pub fn rows(
        &mut self,
        index: usize,
        first: u64,
        count: u64,
        dtype: OutDtype,
    ) -> Result<Vec<f32>> {
        let tensor = &self.set.tensors[index];
        let page = tensor.page_size as u64;
        let cols = tensor.cols();
        if count == 0 || !cols.is_multiple_of(page) || first + count > tensor.rows() {
            return Err(Error::Unsupported(format!(
                "{}: {} rows from row {}, of a tensor of {} rows of {cols} elements on pages of {page}",
                tensor.name,
                count,
                first,
                tensor.rows()
            )));
        }
        let numel = (count * cols) as usize;
        let bytes = numel * size_of::<f32>() + 64;
        if self.dense_bytes < bytes {
            self.dense = DeviceMemory::new(bytes, "allocating the decode's buffer")?;
            self.dense_bytes = bytes;
        }
        // The same tensor, read from the first wanted page.
        let (first_page, pages) = (first * (cols / page), count * (cols / page));
        let round_mode = ffi::round_mode(dtype)?;
        let slot = self.slot()?;
        let mut job = self.job(index as u32, round_mode, self.dense.pointer.cast::<f32>());
        job.packed = unsafe {
            job.packed
                .add((first_page * page * tensor.bits as u64 / 8) as usize)
        };
        // A record stream is bit-packed, one record a page at no whole byte: what is skipped
        // stays a count of bits.
        job.rec_at = first_page as i64 * job.rec_bits as i64;
        if !job.records.is_null() {
            job.knots = null_mut();
        } else {
            job.knots = unsafe { job.knots.add((first_page * tensor.knots as u64) as usize) };
        }
        job.numel = numel as i64;
        job.pages = pages as i64;
        unsafe { write(self.jobs.host.cast::<Job>().add(slot * self.slot_jobs), job) };
        self.page_prefix
            .i64s_at(slot * self.slot_prefix, 2)
            .copy_from_slice(&[0, pages as i64]);
        self.run(slot, &self.page_prefix, 1, pages as i64, PAGES)?;
        self.wait()?;
        self.dense.download_f32s(0, numel)
    }

    /// The jobs of `indices` in slot `slot` of the job buffers, with the block count before
    /// each for every kernel; `dense` is where a decode writes.
    fn place(&mut self, slot: usize, indices: &[u32], round_mode: i32, dense: *mut f32) -> Counts {
        let jobs = unsafe { self.jobs.host.cast::<Job>().add(slot * self.slot_jobs) };
        for (i, &index) in indices.iter().enumerate() {
            unsafe { write(jobs.add(i), self.job(index, round_mode, dense)) };
        }
        // The three count buffers side by side, borrowed one field at a time.
        let (at, len) = (slot * self.slot_prefix, indices.len() + 1);
        let (pages_at, rows_at, tiles_at) = (
            &mut self.page_prefix,
            &mut self.row_prefix,
            &mut self.tile_prefix,
        );
        let page_prefix = pages_at.i64s_at(at, len);
        let row_prefix = rows_at.i64s_at(at, len);
        let tile_prefix = tiles_at.i64s_at(at, len);
        let (mut pages, mut rows, mut tiles) = (0i64, 0i64, 0i64);
        for (i, placed) in indices
            .iter()
            .map(|&index| &self.placed[index as usize])
            .enumerate()
        {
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

#[cfg(test)]
mod tests {
    use super::tiles_a_block;

    #[test]
    fn inputs_that_lie_near_each_other_go_into_the_device_in_one_copy() {
        use super::staged_runs;
        // A layer's projections as an archive orders them by name, 1536 values each: down,
        // gate, k, o, q, up, v. A launch of q, k and v is one copy of the five between.
        let at = |n: usize| (1536 * n, 1536 * (n + 1));
        assert_eq!(
            staged_runs(&[at(2), at(4), at(6)], super::STAGE_GAP),
            vec![(1536 * 2, 1536 * 7)]
        );
        // Far apart: two copies. Next to each other: one, with no gap allowed.
        let far = 1 << 20;
        assert_eq!(
            staged_runs(&[at(0), (far, far + 1536)], super::STAGE_GAP),
            vec![at(0), (far, far + 1536)]
        );
        assert_eq!(staged_runs(&[(0, 4), (4, 8)], 0), vec![(0, 8)]);
        assert!(staged_runs(&[], super::STAGE_GAP).is_empty());
    }

    #[test]
    fn a_launch_spreads_its_tiles_over_blocks_enough_and_no_further() {
        // Aimed at 480 blocks, a twentieth of what this kernel holds on the device.
        // A wide tensor: its 96 blocks take six tiles each, in ten groups.
        assert_eq!(tiles_a_block(96, 28, 480), 6);
        // A narrow one has blocks enough: each takes every tile.
        assert_eq!(tiles_a_block(1120, 28, 480), 28);
        // One tile to give: one a block.
        assert_eq!(tiles_a_block(1000, 1, 480), 1);
        // Aimed at a block, or at none: every block takes every tile.
        assert_eq!(tiles_a_block(2, 28, 1), 28);
        assert_eq!(tiles_a_block(480, 28, 0), 28);
    }
}
