//! `woeq_native`: WoEQ for Python, an extension module named after the file it is
//! built into (`woeq_native.so`, by `cargo build --release -p woeq-py`).
//!
//! One [PyArchive] parses an archive's manifest once. Its tensors are then decoded
//! straight into memory Python already owns (a torch tensor, a numpy array, anything
//! with a writable contiguous buffer), on as many threads as asked, without a copy:
//!
//! ```python
//! import torch, woeq_native
//! archive = woeq_native.Archive("flint-v1.1-waeq-pchip-6bit.waeq")
//! out = torch.empty(archive.shape("lm_head.weight"), dtype=torch.bfloat16)
//! archive.decode_into("lm_head.weight", out, workers=16)
//! ```
//!
//! `decode` allocates instead and hands the result over as DLPack, which torch turns
//! into a tensor without a copy (`torch.from_dlpack`). While a decode runs the GIL is
//! released, so other Python threads may run; they must not touch the output buffer.

use std::collections::VecDeque;
use std::ffi::{CStr, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use std::thread;

use pyo3::exceptions::{PyIOError, PyKeyError, PyNotImplementedError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use woeq::container::Archive;
use woeq::decode::{DecodeOptions, tensor_shape};
use woeq::dtype::OutDtype;
use woeq::{Error, Tensor};

fn python_error(error: Error) -> PyErr {
    match error {
        Error::Io(e) => PyIOError::new_err(e.to_string()),
        Error::NotFound(name) => PyKeyError::new_err(name),
        Error::Unsupported(msg) => PyNotImplementedError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_dtype(name: &str) -> PyResult<OutDtype> {
    OutDtype::parse(name).map_err(|_| {
        PyValueError::new_err(format!(
            "unknown output dtype {name:?}: use bfloat16, float16, float32 or float64"
        ))
    })
}

/// A writable, C-contiguous view of a Python buffer, held until dropped.
struct WritableBuffer {
    view: ffi::Py_buffer,
}

impl WritableBuffer {
    fn get(obj: &Bound<'_, PyAny>) -> PyResult<WritableBuffer> {
        let mut view: ffi::Py_buffer = unsafe { std::mem::zeroed() };
        let flags = ffi::PyBUF_FULL_RO | ffi::PyBUF_WRITABLE | ffi::PyBUF_C_CONTIGUOUS;
        // On failure the exporter has set its own exception; it says what was wrong.
        if unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut view, flags) } == -1 {
            return Err(PyErr::fetch(obj.py()));
        }
        Ok(WritableBuffer { view })
    }
}

impl Drop for WritableBuffer {
    fn drop(&mut self) {
        // SAFETY: the view was filled by PyObject_GetBuffer and is released once, here.
        unsafe { ffi::PyBuffer_Release(&mut self.view) }
    }
}

/// How the items of a destination are typed: by size alone for a buffer, or by a
/// torch dtype name such as `bfloat16` or `uint8` for a tensor.
enum Typing {
    Size(usize),
    Torch(String),
}

/// Where a decode writes: a Python buffer (a numpy array, a bytearray), or the
/// storage of a torch tensor, reached through `data_ptr()` because torch does not
/// export the buffer protocol on every build.
struct Destination<'py> {
    pointer: *mut u8,
    len: usize,
    typing: Typing,
    /// The view that keeps a buffer's memory in place.
    _view: Option<WritableBuffer>,
    /// The owner, alive for as long as the decode writes.
    _owner: &'py Bound<'py, PyAny>,
}

impl<'py> Destination<'py> {
    fn get(out: &'py Bound<'py, PyAny>) -> PyResult<Destination<'py>> {
        if out.hasattr("data_ptr")? && out.hasattr("is_contiguous")? {
            // A torch tensor, recognized the way torch's own extensions recognize one.
            if !out.call_method0("is_contiguous")?.extract::<bool>()? {
                return Err(PyValueError::new_err("the output tensor is not contiguous"));
            }
            let pointer = out.call_method0("data_ptr")?.extract::<usize>()? as *mut u8;
            let numel: usize = out.call_method0("numel")?.extract()?;
            let item_size: usize = out.call_method0("element_size")?.extract()?;
            let dtype = out.getattr("dtype")?.to_string();
            let name = dtype.strip_prefix("torch.").unwrap_or(&dtype).to_string();
            return Ok(Destination {
                pointer,
                len: numel.saturating_mul(item_size),
                typing: Typing::Torch(name),
                _view: None,
                _owner: out,
            });
        }
        let view = WritableBuffer::get(out)?;
        let (pointer, len, item) = (
            view.view.buf as *mut u8,
            view.view.len as usize,
            view.view.itemsize as usize,
        );
        Ok(Destination {
            pointer,
            len,
            typing: Typing::Size(item),
            _view: Some(view),
            _owner: out,
        })
    }

    /// Check that `numel` elements of `dtype` fit at `offset`, and give their byte length.
    ///
    /// A buffer may hold the dtype or plain bytes; a torch tensor must hold the dtype
    /// itself, or bytes, since two of its dtypes share a size. Every element type here
    /// is aligned to its size, so an unaligned destination is refused rather than
    /// written.
    fn check(&self, numel: u64, dtype: OutDtype, offset: usize) -> PyResult<usize> {
        match &self.typing {
            Typing::Size(item) if *item != 0 && *item != dtype.size() && *item != 1 => {
                return Err(PyValueError::new_err(format!(
                    "the output holds {item}-byte items, not {}-byte {}",
                    dtype.size(),
                    dtype.name()
                )));
            }
            Typing::Torch(name) if name != dtype.name() && name != "uint8" => {
                return Err(PyValueError::new_err(format!(
                    "the output is a torch.{name} tensor, not torch.{}",
                    dtype.name()
                )));
            }
            _ => {}
        }
        let needed = numel as usize * dtype.size();
        if self.len < offset.saturating_add(needed) {
            return Err(PyValueError::new_err(format!(
                "the output holds {} bytes, fewer than the {needed} for {numel} elements as {} at byte {offset}",
                self.len,
                dtype.name()
            )));
        }
        if !(self.pointer as usize + offset).is_multiple_of(dtype.size()) {
            return Err(PyValueError::new_err(format!(
                "byte {offset} of the output is not aligned for {}-byte {} elements",
                dtype.size(),
                dtype.name()
            )));
        }
        Ok(needed)
    }
}

/// The address of a range that [Destination::check] approved.
///
/// # Safety
///
/// `offset + len` must lie inside the destination, and its owner must outlive the
/// use of the memory. With the GIL released, nothing else may write there.
unsafe fn range_at(destination: &Destination, offset: usize) -> *mut u8 {
    // SAFETY: the caller guarantees that offset stays within the destination.
    unsafe { destination.pointer.add(offset) }
}

/// An open archive: its manifest is parsed once and shared by every decode.
#[pyclass(name = "Archive", frozen, module = "woeq_native")]
struct PyArchive {
    archive: Archive,
}

#[pymethods]
impl PyArchive {
    #[new]
    fn open(path: &str) -> PyResult<Self> {
        let archive = Archive::open(path).map_err(python_error)?;
        Ok(PyArchive { archive })
    }

    #[getter]
    fn path(&self) -> String {
        self.archive.path().display().to_string()
    }

    fn __repr__(&self) -> String {
        let manifest = self.archive.manifest();
        format!(
            "woeq_native.Archive({:?}, {} tensors, {} bytes of payload)",
            self.archive.path().display().to_string(),
            manifest.tensor_names().count(),
            manifest.payload_bytes
        )
    }

    /// Recompute the payload's SHA-256 and compare it with the manifest.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.archive.verify()).map_err(python_error)
    }

    /// Every tensor the archive stores: standalone entries and trajectory members.
    fn tensor_names(&self) -> Vec<String> {
        self.archive
            .manifest()
            .tensor_names()
            .map(str::to_string)
            .collect()
    }

    /// The names among `names` this module cannot decode yet, so that a caller can
    /// take another path for the whole archive before decoding any of it.
    fn unsupported(&self, names: Vec<String>) -> Vec<String> {
        woeq::decode::unsupported(&self.archive, names)
    }

    /// The shape a tensor decodes with.
    fn shape(&self, name: &str) -> PyResult<Vec<u64>> {
        tensor_shape(&self.archive, name).map_err(python_error)
    }

    /// The number of elements a tensor decodes to.
    fn numel(&self, name: &str) -> PyResult<u64> {
        Ok(tensor_shape(&self.archive, name)
            .map_err(python_error)?
            .iter()
            .product())
    }

    /// Decode one tensor into `out`: a contiguous torch tensor of the dtype, or a
    /// writable contiguous buffer (a numpy array of the dtype, or of bytes).
    ///
    /// A trajectory member is evaluated at its own depth unless `x` is given. The
    /// result is the same for any `workers`.
    #[pyo3(signature = (name, out, dtype = "bfloat16", workers = 1, x = None))]
    fn decode_into(
        &self,
        py: Python<'_>,
        name: &str,
        out: &Bound<'_, PyAny>,
        dtype: &str,
        workers: usize,
        x: Option<f64>,
    ) -> PyResult<()> {
        let dtype = parse_dtype(dtype)?;
        let (entry, member) = self.archive.lookup(name).map_err(python_error)?;
        let destination = Destination::get(out)?;
        let needed = destination.check(self.numel(name)?, dtype, 0)?;
        let options = DecodeOptions { dtype, workers };
        // SAFETY: the range is the one `check` approved, and `out` is alive for the call.
        let target = unsafe { std::slice::from_raw_parts_mut(range_at(&destination, 0), needed) };
        py.detach(|| match member {
            Some(member) => {
                woeq::decode::decode_member_into(&self.archive, entry, member, x, &options, target)
            }
            None => woeq::decode::decode_entry_into(&self.archive, entry, &options, target),
        })
        .map_err(python_error)
    }

    /// Decode many tensors into one destination, each at its byte offset, on
    /// `workers` threads that take tensors largest first.
    ///
    /// `pieces` is a list of `(name, byte_offset)`. The ranges must not overlap and
    /// must start on an element boundary. This is how a loader fills a merged
    /// parameter, such as one layer's stacked experts, in place.
    #[pyo3(signature = (pieces, out, dtype = "bfloat16", workers = 1))]
    fn decode_into_many(
        &self,
        py: Python<'_>,
        pieces: Vec<(String, usize)>,
        out: &Bound<'_, PyAny>,
        dtype: &str,
        workers: usize,
    ) -> PyResult<()> {
        let dtype = parse_dtype(dtype)?;
        let destination = Destination::get(out)?;
        let mut jobs: Vec<Piece> = Vec::with_capacity(pieces.len());
        for (name, offset) in pieces {
            let (entry, member) = self.archive.lookup(&name).map_err(python_error)?;
            let len = destination.check(self.numel(&name)?, dtype, offset)?;
            jobs.push(Piece {
                entry,
                member,
                name,
                offset,
                len,
            });
        }
        // Overlapping pieces would be two threads writing one byte: refuse them.
        jobs.sort_by_key(|job| job.offset);
        if let Some(pair) = jobs
            .windows(2)
            .find(|pair| pair[0].offset + pair[0].len > pair[1].offset)
        {
            return Err(PyValueError::new_err(format!(
                "pieces {:?} and {:?} overlap in the output",
                pair[0].name, pair[1].name
            )));
        }
        // The largest first, so the threads finish together.
        jobs.sort_by_key(|job| std::cmp::Reverse(job.len));
        let queue = Mutex::new(VecDeque::from(jobs));
        let base = SendPtr(destination.pointer);
        let failures = Mutex::new(Vec::new());
        py.detach(|| {
            thread::scope(|scope| {
                for _ in 0..workers.max(1) {
                    let (queue, failures) = (&queue, &failures);
                    scope.spawn(move || {
                        loop {
                            let job = match queue.lock() {
                                Ok(mut queue) => queue.pop_front(),
                                Err(_) => None,
                            };
                            let Some(job) = job else { break };
                            // SAFETY: the job's range was checked to lie inside the destination, aligned, and clear of every other job's.
                            let target = unsafe {
                                std::slice::from_raw_parts_mut(base.at(job.offset), job.len)
                            };
                            let options = DecodeOptions { dtype, workers: 1 };
                            let decoded = match job.member {
                                Some(member) => woeq::decode::decode_member_into(
                                    &self.archive,
                                    job.entry,
                                    member,
                                    None,
                                    &options,
                                    target,
                                ),
                                None => woeq::decode::decode_entry_into(
                                    &self.archive,
                                    job.entry,
                                    &options,
                                    target,
                                ),
                            };
                            if let Err(e) = decoded {
                                failures.lock().unwrap().push(format!("{}: {e}", job.name));
                            }
                        }
                    });
                }
            });
        });
        let failures = failures.into_inner().unwrap();
        if let Some(first) = failures.first() {
            return Err(PyValueError::new_err(format!(
                "{first}{}",
                if failures.len() > 1 {
                    format!(" (and {} more)", failures.len() - 1)
                } else {
                    String::new()
                }
            )));
        }
        Ok(())
    }

    /// Decode one tensor into memory of its own and hand it over as DLPack.
    #[pyo3(signature = (name, dtype = "bfloat16", workers = 1, x = None))]
    fn decode(
        &self,
        py: Python<'_>,
        name: &str,
        dtype: &str,
        workers: usize,
        x: Option<f64>,
    ) -> PyResult<PyTensor> {
        let dtype = parse_dtype(dtype)?;
        let options = DecodeOptions { dtype, workers };
        let archive = &self.archive;
        let tensor = py
            .detach(|| match x {
                Some(x) => woeq::decode::decode_named_at(archive, name, Some(x), &options),
                None => woeq::decode::decode_named(archive, name, &options),
            })
            .map_err(python_error)?;
        Ok(PyTensor {
            tensor: Arc::new(tensor),
        })
    }
}

/// The destination's base address for the decode threads. The pieces were checked
/// to lie inside it and not to overlap, so the threads write disjoint memory.
#[derive(Clone, Copy)]
struct SendPtr(*mut u8);

unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    /// The address `offset` bytes in, for a range already checked to lie inside.
    fn at(self, offset: usize) -> *mut u8 {
        // SAFETY: the caller has verified that offset + len stays within the destination.
        unsafe { self.0.add(offset) }
    }
}

/// One tensor of `decode_into_many`, with where it goes.
struct Piece<'a> {
    entry: &'a woeq::container::Entry,
    member: Option<usize>,
    name: String,
    offset: usize,
    len: usize,
}

/// A decoded tensor owned by this module, to be consumed through DLPack.
#[pyclass(name = "Tensor", frozen, module = "woeq_native")]
struct PyTensor {
    tensor: Arc<Tensor>,
}

#[pymethods]
impl PyTensor {
    /// The DLPack capsule consumers call for: `torch.from_dlpack(tensor)` takes it.
    ///
    /// The keyword arguments of the DLPack protocol that a CPU producer can accept
    /// are taken and ignored; `copy` is deliberately not among them, so a consumer
    /// that asks for a copy makes it itself.
    #[pyo3(signature = (stream = None, max_version = None, dl_device = None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<Bound<'py, PyAny>>,
        dl_device: Option<(i32, i32)>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if let Some((device_type, _)) = dl_device
            && device_type != DLPACK_CPU
        {
            return Err(PyValueError::new_err("woeq_native tensors live on the CPU"));
        }
        let _ = (stream, max_version);
        let tensor = &self.tensor;
        let ndim = tensor.shape.len();
        let mut shape: Vec<i64> = tensor.shape.iter().map(|&d| d as i64).collect();
        let mut strides: Vec<i64> = vec![1; ndim];
        for i in (0..ndim.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        shape.resize(ndim.max(1), 0);
        strides.resize(ndim.max(1), 1);
        let shape_ptr = Box::into_raw(shape.into_boxed_slice()) as *mut i64;
        let strides_ptr = Box::into_raw(strides.into_boxed_slice()) as *mut i64;
        let dtype = match tensor.dtype {
            OutDtype::Float16 => DLDataType {
                code: DLPACK_FLOAT,
                bits: 16,
                lanes: 1,
            },
            OutDtype::BFloat16 => DLDataType {
                code: DLPACK_BFLOAT,
                bits: 16,
                lanes: 1,
            },
            OutDtype::Float32 => DLDataType {
                code: DLPACK_FLOAT,
                bits: 32,
                lanes: 1,
            },
            OutDtype::Float64 => DLDataType {
                code: DLPACK_FLOAT,
                bits: 64,
                lanes: 1,
            },
        };
        // DLPack takes ownership through this manager; the capsule is what hands it over.
        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: tensor.data.as_ptr() as *mut c_void,
                device: DLDevice {
                    device_type: DLPACK_CPU,
                    device_id: 0,
                },
                ndim: ndim as i32,
                dtype,
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: Arc::into_raw(Arc::clone(tensor)) as *mut c_void,
            deleter: release_dltensor,
        });
        let pointer =
            NonNull::new(Box::into_raw(managed).cast::<c_void>()).expect("a box has an address");
        // SAFETY: the pointer is to a live DLManagedTensor that the destructor frees once,
        // and the name is a valid static C string.
        unsafe {
            PyCapsule::new_with_pointer_and_destructor(
                py,
                pointer,
                c"dltensor",
                Some(dlpack_capsule_destructor),
            )
        }
    }

    /// DLPack's device: the CPU.
    fn __dlpack_device__(&self) -> (i32, i32) {
        (DLPACK_CPU, 0)
    }

    fn shape(&self) -> Vec<u64> {
        self.tensor.shape.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "woeq_native.Tensor(shape={:?}, dtype={})",
            self.tensor.shape,
            self.tensor.dtype.name()
        )
    }
}

const DLPACK_CPU: i32 = 1;
const DLPACK_FLOAT: u8 = 2;
const DLPACK_BFLOAT: u8 = 4;

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: unsafe extern "C" fn(*mut DLManagedTensor),
}

/// The destructor of a capsule that still owns its tensor. A consumer that took the
/// tensor renamed the capsule "used_dltensor" and runs the DLPack deleter itself.
unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: Python calls this with the capsule itself, while it is still intact.
    unsafe {
        let name = ffi::PyCapsule_GetName(capsule.cast());
        let consumed = name.is_null() || CStr::from_ptr(name) != c"dltensor";
        if consumed {
            return;
        }
        let managed = ffi::PyCapsule_GetPointer(capsule.cast(), c"dltensor".as_ptr())
            .cast::<DLManagedTensor>();
        if !managed.is_null() {
            release_dltensor(managed);
        }
    }
}

/// Give up the tensor, the DLPack arrays and the record itself once nobody needs them.
unsafe extern "C" fn release_dltensor(managed: *mut DLManagedTensor) {
    // SAFETY: `managed` is the box this module made for DLPack, and the arrays and
    // the tensor count are its own; each of them is released here, once.
    unsafe {
        let managed = Box::from_raw(managed);
        let count = managed.dl_tensor.ndim.max(1) as usize;
        drop(Arc::from_raw(managed.manager_ctx as *mut Tensor));
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            managed.dl_tensor.shape,
            count,
        )));
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            managed.dl_tensor.strides,
            count,
        )));
    }
}

/// Whether this module reads page curve records: a `.waeq` archive whose blobs keep
/// `curve_record` decodes here with no detour through the package's own decoder. A caller
/// asks by name, so a module from before the records were read simply lacks the function.
#[pyfunction]
fn reads_curve_records() -> bool {
    true
}

#[pymodule]
fn woeq_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyArchive>()?;
    module.add_class::<PyTensor>()?;
    module.add_function(wrap_pyfunction!(reads_curve_records, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
