//! A decoded tensor.

use crate::dtype::OutDtype;

/// A decoded tensor: its shape and its little-endian elements, contiguous and row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub shape: Vec<u64>,
    pub dtype: OutDtype,
    pub data: Vec<u8>,
}

impl Tensor {
    /// A zeroed tensor of `shape` in `dtype`. The bytes are 8-byte aligned, so they can
    /// be viewed as elements of any supported dtype.
    pub fn zeros(shape: Vec<u64>, dtype: OutDtype) -> Tensor {
        let numel: u64 = shape.iter().product();
        Tensor {
            shape,
            dtype,
            data: aligned_zeroes(numel as usize * dtype.size()),
        }
    }

    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    /// The elements as float32, when the tensor is float32.
    pub fn as_f32(&self) -> &[f32] {
        assert_eq!(self.dtype, OutDtype::Float32);
        view_ref(&self.data)
    }

    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert_eq!(self.dtype, OutDtype::Float32);
        view_mut(&mut self.data)
    }

    /// Take the elements of a float32 tensor as their own vector.
    pub fn into_f32_vec(self) -> Vec<f32> {
        assert_eq!(self.dtype, OutDtype::Float32);
        assert_eq!(self.data.len() % 4, 0);
        let mut bytes = std::mem::ManuallyDrop::new(self.data);
        let pointer = bytes.as_mut_ptr() as *mut f32;
        // SAFETY: the vector is 8-byte aligned (aligned_zeroes) and holds whole f32 values.
        unsafe { Vec::from_raw_parts(pointer, bytes.len() / 4, bytes.capacity() / 4) }
    }

    /// The stored bits of a bfloat16 tensor.
    pub fn as_bf16_bits(&self) -> &[u16] {
        assert_eq!(self.dtype, OutDtype::BFloat16);
        view_ref(&self.data)
    }

    /// SHA-256 of the element bytes: what the golden files record of a decoded tensor.
    pub fn sha256(&self) -> String {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(&self.data);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// View a slice of bytes as the values they hold. A tensor's bytes come from
/// [aligned_zeroes], and so do the `Vec<u8>` buffers of chunked reads, whose
/// starts fall on element boundaries; both keep the alignment of every element used here.
pub fn view_ref<T: Copy>(bytes: &[u8]) -> &[T] {
    assert_eq!(bytes.len() % std::mem::size_of::<T>(), 0);
    assert_eq!(bytes.as_ptr() as usize % std::mem::align_of::<T>(), 0);
    // SAFETY: length and alignment checked above; T is Copy and only ever a plain float or its bits.
    unsafe {
        std::slice::from_raw_parts(
            bytes.as_ptr() as *const T,
            bytes.len() / std::mem::size_of::<T>(),
        )
    }
}

/// The writable counterpart of [view_ref].
pub fn view_mut<T: Copy>(bytes: &mut [u8]) -> &mut [T] {
    assert_eq!(bytes.len() % std::mem::size_of::<T>(), 0);
    assert_eq!(bytes.as_ptr() as usize % std::mem::align_of::<T>(), 0);
    // SAFETY: as in view_ref; the borrow is exclusive for the whole slice.
    unsafe {
        std::slice::from_raw_parts_mut(
            bytes.as_mut_ptr() as *mut T,
            bytes.len() / std::mem::size_of::<T>(),
        )
    }
}

/// A buffer of zeroes whose start is aligned for every element type in use.
pub fn aligned_zeroes(len: usize) -> Vec<u8> {
    let words = len.div_ceil(8);
    let mut buffer: Vec<u64> = vec![0; words];
    let pointer = buffer.as_mut_ptr() as *mut u8;
    let capacity = words * 8;
    std::mem::forget(buffer);
    // SAFETY: the buffer was allocated for `words` u64 and its alignment is at least 8.
    unsafe { Vec::from_raw_parts(pointer, len, capacity) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_tensor_is_aligned_and_sized() {
        let t = Tensor::zeros(vec![3, 5], OutDtype::BFloat16);
        assert_eq!(t.numel(), 15);
        assert_eq!(t.data.len(), 30);
        assert_eq!(t.as_bf16_bits().len(), 15);
        assert!(t.data.iter().all(|&b| b == 0));
        let hash = t.sha256();
        assert_eq!(hash.len(), 64);
        assert!(
            hash.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        );
    }

    #[test]
    fn an_f32_tensor_yields_its_elements() {
        let mut t = Tensor::zeros(vec![4], OutDtype::Float32);
        t.as_f32_mut()[2] = 1.5;
        let values = t.into_f32_vec();
        assert_eq!(values, vec![0.0, 0.0, 1.5, 0.0]);
    }

    #[test]
    fn aligned_buffers_cover_odd_lengths() {
        for len in [0, 1, 7, 8, 9, 100] {
            let buffer = aligned_zeroes(len);
            assert_eq!(buffer.len(), len);
            assert!(buffer.iter().all(|&b| b == 0));
            assert_eq!(buffer.as_ptr() as usize % 8, 0);
        }
    }
}
