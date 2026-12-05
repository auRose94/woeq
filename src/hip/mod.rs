//! Multiplying from an archive's pages on a GPU through HIP, the runtime ROCm's compilers
//! target: the weights never leave their packed form, and the archive is read where its
//! file is mapped, with no copy. Behind the `hip` feature, since it takes ROCm's `hipcc`
//! to build.
//!
//! A block of threads takes a row of a matrix and walks its pages, rebuilding each page's
//! level table from its knot values with the same float32 operations as the CPU decoder, so
//! the levels are the same bits. For the published pages (eight knots, sixteen levels, 512
//! elements of 4 bits) a second kernel has eight threads build eight tables at once, and for
//! runs of rows that fill whole pages, of 3 to 6 bits, a third takes eight runs at a time,
//! reading the input once for the eight. [Matmul] gives every tensor the one kernel that takes
//! it.
//!
//! ```no_run
//! use woeq::container::Archive;
//! use woeq::dtype::OutDtype;
//! use woeq::hip::{Device, Matmul};
//! use woeq::pages::page_tensors;
//!
//! let archive = Archive::open("flint-v1.1-waeq-pchip-4bit.waeq")?;
//! let device = Device::new()?;
//! let mapped = device.map(archive.path())?;
//! let set = page_tensors(&archive)?;
//! let mut matmul = Matmul::new(&mapped, &set, archive.payload_start())?;
//! let head = set.tensor("lm_head.weight").expect("the tensor is there");
//! let cols = set.tensors[head].cols() as usize;
//! matmul.set_input(head, &vec![0.5; cols]);
//! let seconds = matmul.multiply(&[head as u32], OutDtype::BFloat16)?;
//! let y = matmul.output(head);
//! # let _ = seconds;
//! # Ok::<(), woeq::Error>(())
//! ```
//!
//! A layer needs the one before it, so a model runs a layer at a time, and the launches of
//! those layers can queue: [Matmul::launch] makes them without waiting, each launch's jobs in
//! their own slot of a ring, and [Matmul::wait] waits for them together, which is worth about
//! 20 µs a layer over waiting after each.
//!
//! Several inputs at once, a batch, go through kernels of their own: [Matmul::set_inputs]
//! copies every tensor's inputs for it into the device's own memory, where the kernels read
//! them again for every tile of columns, and [Matmul::multiply_batch] gives every input the
//! same bits as that input's product alone. A page's table and a thread's decoded weights
//! serve them all, so the weights are read once whatever the count.
//!
//! Nothing here limits how long a launch runs. On a GPU that also drives a display, a
//! kernel that outruns the driver's hang limit resets the graphics stack; the guard to
//! take is in `examples/hip_bench.rs`, which measures the kernel on small tensors first and
//! refuses launches its rate says will run long.

/// The knots the kernels' tables take. A tensor on a curve of more is refused, with an
/// error that says so; `kernels.hip` has the same number.
pub const MAX_KNOTS: usize = 16;
/// The levels the kernels' tables take, the pages of 8 bits. A tensor on a curve of more is
/// refused; `kernels.hip` has the same number. The kernel for runs of rows is compiled for
/// pages of 3 to 6 bits; wider pages go through the generic kernels.
pub const MAX_LEVELS: usize = 256;
/// The runs a block of the kernel for runs of rows takes at a time.
pub use crate::pages::TILE_RUNS;
/// The inputs a thread of the kernels for a batch keeps sums for, a tile. `kernels.hip` has
/// the same number.
pub const COLUMNS: usize = 4;

mod check;
mod device;
mod ffi;
mod matmul;

pub use check::{CHECK_LIMIT, Check, check, pattern};
pub use device::{Device, MappedArchive};
pub use matmul::{Latency, Matmul};
