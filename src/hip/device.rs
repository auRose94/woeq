//! The runtime, an archive mapped for it, and the two kinds of buffer.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::ptr::null_mut;
use std::slice;

use memmap2::Mmap;

use crate::error::Result;

use super::ffi;

/// The bytes a mapping is registered in: the page size of the file's mapping.
const PAGE_BYTES: usize = 4096;

/// The HIP runtime on this machine's first GPU.
#[derive(Debug)]
pub struct Device {
    name: String,
    compute_units: usize,
    wave_size: usize,
}

impl Device {
    /// Starts the runtime and takes the first GPU.
    pub fn new() -> Result<Device> {
        let mut name = [0 as c_char; 256];
        let (mut compute_units, mut wave_size) = (0i32, 0i32);
        ffi::check(
            unsafe {
                ffi::wq_init(
                    name.as_mut_ptr(),
                    name.len() as i32,
                    &mut compute_units,
                    &mut wave_size,
                )
            },
            "starting HIP",
        )?;
        Ok(Device {
            name: unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            compute_units: compute_units as usize,
            wave_size: wave_size as usize,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn compute_units(&self) -> usize {
        self.compute_units
    }

    pub fn wave_size(&self) -> usize {
        self.wave_size
    }

    /// Maps a file read-only and pins its pages for the device, which then reads them where
    /// they lie: for an archive, no copy of the weights.
    pub fn map(&self, path: impl AsRef<Path>) -> Result<MappedArchive> {
        let file = File::open(path)?;
        let mapping = unsafe { Mmap::map(&file)? };
        let bytes = mapping.len().div_ceil(PAGE_BYTES) * PAGE_BYTES;
        let host = mapping.as_ptr().cast_mut().cast::<c_void>();
        ffi::check(
            unsafe { ffi::wq_register(host, bytes) },
            "registering the file with the device",
        )?;
        let mut base = null_mut();
        let code = unsafe { ffi::wq_device_pointer(host, &mut base) };
        if code != 0 {
            unsafe { ffi::wq_unregister(host) };
            ffi::check(code, "mapping the file for the device")?;
        }
        Ok(MappedArchive {
            mapping,
            base: base.cast::<u8>(),
        })
    }
}

/// A file mapped read-only and pinned for the device. While it lives, the kernels read the
/// file through [MappedArchive::base].
pub struct MappedArchive {
    mapping: Mmap,
    base: *const u8,
}

impl MappedArchive {
    /// The file's first byte as the device sees it.
    pub fn base(&self) -> *const u8 {
        self.base
    }
}

impl Drop for MappedArchive {
    fn drop(&mut self) {
        unsafe { ffi::wq_unregister(self.mapping.as_ptr().cast_mut().cast()) };
    }
}

impl fmt::Debug for MappedArchive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedArchive")
            .field("bytes", &self.mapping.len())
            .finish()
    }
}

/// Host memory the device reads and writes in place.
pub(crate) struct Shared {
    pub(crate) host: *mut c_void,
    pub(crate) dev: *mut c_void,
}

impl Shared {
    pub(crate) fn new(bytes: usize, what: &str) -> Result<Shared> {
        let (mut host, mut dev) = (null_mut(), null_mut());
        ffi::check(
            unsafe { ffi::wq_alloc_shared(bytes, &mut host, &mut dev) },
            what,
        )?;
        Ok(Shared { host, dev })
    }

    pub(crate) fn f32s(&mut self, len: usize) -> &mut [f32] {
        unsafe { slice::from_raw_parts_mut(self.host.cast::<f32>(), len) }
    }

    /// `len` values from `at`, in values, as they are.
    pub(crate) fn f32s_ref(&self, at: usize, len: usize) -> &[f32] {
        unsafe { slice::from_raw_parts(self.host.cast::<f32>().add(at), len) }
    }

    /// `len` values from `at`, in values.
    pub(crate) fn f32s_at(&mut self, at: usize, len: usize) -> &mut [f32] {
        unsafe { slice::from_raw_parts_mut(self.host.cast::<f32>().add(at), len) }
    }

    /// `len` values from `at`, in values.
    pub(crate) fn i64s_at(&mut self, at: usize, len: usize) -> &mut [i64] {
        unsafe { slice::from_raw_parts_mut(self.host.cast::<i64>().add(at), len) }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        unsafe { ffi::wq_free(self.host) };
    }
}

/// The device's own memory, which the host reaches through copies.
pub(crate) struct DeviceMemory {
    pub(crate) pointer: *mut c_void,
}

impl DeviceMemory {
    pub(crate) fn new(bytes: usize, what: &str) -> Result<DeviceMemory> {
        let mut pointer = null_mut();
        ffi::check(unsafe { ffi::wq_alloc_device(bytes, &mut pointer) }, what)?;
        Ok(DeviceMemory { pointer })
    }

    /// `count` floats from `offset`, a float offset.
    pub(crate) fn download_f32s(&self, offset: usize, count: usize) -> Result<Vec<f32>> {
        let mut values = vec![0.0f32; count];
        let at = unsafe {
            self.pointer
                .cast::<u8>()
                .add(offset * std::mem::size_of::<f32>())
        };
        ffi::check(
            unsafe {
                ffi::wq_download(
                    values.as_mut_ptr().cast(),
                    at.cast(),
                    std::mem::size_of_val(values.as_slice()),
                )
            },
            "downloading from the device",
        )?;
        Ok(values)
    }

    /// `values` copied to `offset`, a float offset.
    pub(crate) fn upload_f32s(&self, offset: usize, values: &[f32]) -> Result<()> {
        let at = unsafe {
            self.pointer
                .cast::<u8>()
                .add(offset * std::mem::size_of::<f32>())
        };
        ffi::check(
            unsafe {
                ffi::wq_upload(
                    at.cast(),
                    values.as_ptr().cast(),
                    std::mem::size_of_val(values),
                )
            },
            "uploading to the device",
        )
    }

    /// `values` copied to `offset`, a float offset, left to the stream, in order before what
    /// is launched on it after. `values` lies in pinned host memory, and nothing writes it
    /// again until the stream has passed the copy.
    pub(crate) fn upload_f32s_async(&self, offset: usize, values: &[f32]) -> Result<()> {
        let at = unsafe {
            self.pointer
                .cast::<u8>()
                .add(offset * std::mem::size_of::<f32>())
        };
        ffi::check(
            unsafe {
                ffi::wq_upload_async(
                    at.cast(),
                    values.as_ptr().cast(),
                    std::mem::size_of_val(values),
                )
            },
            "uploading to the device",
        )
    }
}

impl Drop for DeviceMemory {
    fn drop(&mut self) {
        unsafe { ffi::wq_free_device(self.pointer) };
    }
}
