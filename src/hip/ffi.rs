//! The kernels' C interface: the two structs a job is built from, and the calls.

use std::ffi::{CStr, c_char, c_void};

use crate::dtype::OutDtype;
use crate::error::{Error, Result};

/// The generic product: one block a row, over the jobs' rows.
pub(crate) const ROWS: i32 = 0;
/// The dense decode of the jobs' pages: one block a page, over the jobs' pages.
pub(crate) const PAGES: i32 = 1;
/// The product for the published pages: one block a row, over the jobs' rows.
pub(crate) const PUBLISHED: i32 = 2;
/// The product for runs of rows that fill whole pages: one block a run of runs, over the
/// jobs' runs of runs.
pub(crate) const TILES: i32 = 3;
/// The generic product for a batch of inputs: one block a row, over the jobs' rows.
pub(crate) const ROWS_BATCH: i32 = 4;
/// The product of a batch for runs of one row that fill whole pages: one block a run of runs,
/// over the jobs' runs of runs.
pub(crate) const TILES_BATCH: i32 = 5;

/// What every page of a tensor shares about its curve, as the kernels read it.
#[repr(C)]
pub(crate) struct Curve {
    pub(crate) knots: i32,
    pub(crate) levels: i32,
    pub(crate) gaps: *const f32,
    pub(crate) w1: *const f32,
    pub(crate) w2: *const f32,
    /// Four Hermite basis values a level.
    pub(crate) basis: *const f32,
    pub(crate) interval: *const i32,
}

/// One tensor as a job: where its pages are, and its buffers. `kernels.hip` holds the same
/// struct, field for field.
#[repr(C)]
pub(crate) struct Job {
    pub(crate) packed: *const u8,
    /// Float16 bits, `[pages, knots]`.
    pub(crate) knots: *const u16,
    pub(crate) x: *const f32,
    pub(crate) y: *mut f32,
    /// The dense decode's buffer.
    pub(crate) dense: *mut f32,
    pub(crate) numel: i64,
    pub(crate) cols: i64,
    pub(crate) pages: i64,
    pub(crate) bits: i32,
    pub(crate) page_size: i32,
    pub(crate) round_mode: i32,
    /// The rows a run of the tiled kernel takes.
    pub(crate) row_step: i32,
    pub(crate) curve: *const Curve,
    /// The pages' curve records, in the knot values' place, with the table of curves and
    /// the steps of its six inner knots; null, and the three numbers under it 0, when the
    /// knot values are float16 as they lie.
    pub(crate) records: *const u8,
    pub(crate) templates: *const i16,
    pub(crate) steps: *const u8,
    /// Bits of the record stream before the job's first page, as `Matmul::rows` reads a
    /// row range apart.
    pub(crate) rec_at: i64,
    /// Bits a page's record: 67, 73 or 35.
    pub(crate) rec_bits: i32,
    pub(crate) curve_bits: i32,
    pub(crate) inner_bits: i32,
}

unsafe extern "C" {
    pub(crate) fn wq_init(
        name: *mut c_char,
        capacity: i32,
        compute_units: *mut i32,
        wave_size: *mut i32,
    ) -> i32;
    pub(crate) fn wq_register(host: *mut c_void, bytes: usize) -> i32;
    pub(crate) fn wq_unregister(host: *mut c_void) -> i32;
    pub(crate) fn wq_device_pointer(host: *mut c_void, dev: *mut *mut c_void) -> i32;
    pub(crate) fn wq_alloc_shared(
        bytes: usize,
        host: *mut *mut c_void,
        dev: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn wq_free(memory: *mut c_void) -> i32;
    pub(crate) fn wq_alloc_device(bytes: usize, dev: *mut *mut c_void) -> i32;
    pub(crate) fn wq_free_device(memory: *mut c_void) -> i32;
    pub(crate) fn wq_download(host: *mut c_void, dev: *const c_void, bytes: usize) -> i32;
    pub(crate) fn wq_upload(dev: *mut c_void, host: *const c_void, bytes: usize) -> i32;
    pub(crate) fn wq_upload_async(dev: *mut c_void, host: *const c_void, bytes: usize) -> i32;
    pub(crate) fn wq_run(
        jobs: *const Job,
        prefix: *const i64,
        njobs: i32,
        blocks: i64,
        mode: i32,
    ) -> i32;
    /// The product for `columns` inputs of every job at once, mode 4 or 5; each job's outputs
    /// lie an input's `stride` values apart. A block takes `tile_block` tiles of the inputs.
    pub(crate) fn wq_run_batch(
        jobs: *const Job,
        prefix: *const i64,
        njobs: i32,
        blocks: i64,
        mode: i32,
        columns: i32,
        tile_block: i32,
        stride: i64,
    ) -> i32;
    pub(crate) fn wq_table(jobs: *const Job, page: i64, out: *mut f32) -> i32;
    pub(crate) fn wq_compute_units() -> i32;
    pub(crate) fn wq_sync() -> i32;
    pub(crate) fn wq_stream_sync() -> i32;
    pub(crate) fn wq_mark(flag: *mut u32, value: u32) -> i32;
    pub(crate) fn wq_launch_nothing() -> i32;
    pub(crate) fn wq_error_string(code: i32) -> *const c_char;
}

/// How the kernels round a level to `dtype`.
pub(crate) fn round_mode(dtype: OutDtype) -> Result<i32> {
    match dtype {
        OutDtype::Float32 => Ok(0),
        OutDtype::Float16 => Ok(1),
        OutDtype::BFloat16 => Ok(2),
        OutDtype::Float64 => Err(Error::Unsupported("float64 levels on the GPU".into())),
    }
}

/// A kernel's error code into an error that says what was being done.
pub(crate) fn check(code: i32, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe { CStr::from_ptr(wq_error_string(code)) }.to_string_lossy();
    Err(Error::Gpu(format!("{what}: {message}")))
}
