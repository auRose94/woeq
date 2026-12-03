//! Tight bit-packing: unsigned fields of 1 to 8 bits in a little-endian bitstream.
//!
//! Field `i` occupies the bits `[i * bits, (i + 1) * bits)`, counted from the least
//! significant bit of the first byte: the layout `pack_bits` of the Python package writes.

use crate::error::{Error, Result};

/// Bytes that `n` fields of `bits` bits fill.
pub const fn packed_len(n: usize, bits: u32) -> usize {
    (n * bits as usize).div_ceil(8)
}

fn check_width(bits: u32) -> Result<usize> {
    if !(1..=8).contains(&bits) {
        return Err(Error::Format(format!(
            "a bit width in 1..=8 is required, got {bits}"
        )));
    }
    Ok(bits as usize)
}

/// Unpack the first `out.len()` fields of the stream, which has to hold them all.
pub fn unpack_into(data: &[u8], bits: u32, out: &mut [u8]) -> Result<()> {
    let width = check_width(bits)?;
    let needed = (out.len() * width).div_ceil(8);
    if data.len() < needed {
        return Err(Error::Format(format!(
            "the packed coordinates hold {} bytes, fewer than the {needed} needed",
            data.len()
        )));
    }
    match width {
        8 => out.copy_from_slice(&data[..out.len()]),
        4 => {
            for (pair, chunk) in data.iter().zip(out.chunks_mut(2)) {
                match chunk {
                    [lo, hi] => {
                        *lo = pair & 0x0f;
                        *hi = pair >> 4;
                    }
                    [lo] => *lo = pair & 0x0f,
                    _ => unreachable!("chunks of 1 or 2"),
                }
            }
        }
        2 => {
            for (byte, chunk) in data.iter().zip(out.chunks_mut(4)) {
                for (lane, slot) in chunk.iter_mut().enumerate() {
                    *slot = (byte >> (2 * lane as u8)) & 0x03;
                }
            }
        }
        1 => {
            for (byte, chunk) in data.iter().zip(out.chunks_mut(8)) {
                for (lane, slot) in chunk.iter_mut().enumerate() {
                    *slot = (byte >> lane as u8) & 1;
                }
            }
        }
        // 3, 5, 6 and 7: every field starts in one byte and may end in the next.
        width => {
            let mask = (1u16 << width) - 1;
            for (i, slot) in out.iter_mut().enumerate() {
                let bit = i * width;
                let byte = bit >> 3;
                let window = u16::from(data[byte])
                    | (u16::from(data.get(byte + 1).copied().unwrap_or(0)) << 8);
                *slot = ((window >> (bit & 7)) & mask) as u8;
            }
        }
    }
    Ok(())
}

/// Unpack `count` fields that start `skip` fields into the stream, into the start of `out`.
pub fn unpack_range(
    data: &[u8],
    skip: usize,
    count: usize,
    bits: u32,
    out: &mut [u8],
) -> Result<()> {
    let width = check_width(bits)?;
    if out.len() < count {
        return Err(Error::Format(format!(
            "{count} fields do not fit a buffer of {}",
            out.len()
        )));
    }
    let needed = ((skip + count) * width).div_ceil(8);
    if data.len() < needed {
        return Err(Error::Format(format!(
            "the packed coordinates hold {} bytes, fewer than the {needed} needed",
            data.len()
        )));
    }
    // A field of at most 8 bits that starts in one byte ends no later than the next.
    let mask = (1u16 << width) - 1;
    for (i, slot) in out[..count].iter_mut().enumerate() {
        let bit = (skip + i) * width;
        let byte = bit >> 3;
        let window =
            u16::from(data[byte]) | (u16::from(data.get(byte + 1).copied().unwrap_or(0)) << 8);
        *slot = ((window >> (bit & 7)) & mask) as u8;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout as the docstring defines it, read bit by bit.
    fn reference(data: &[u8], n: usize, bits: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                (0..bits).fold(0u8, |value, j| {
                    value | (((data[(i * bits + j) / 8] >> ((i * bits + j) % 8)) & 1) << j)
                })
            })
            .collect()
    }

    #[test]
    fn every_width_matches_the_bit_by_bit_reading() {
        let data: Vec<u8> = (0..=255u8).cycle().take(30_001).collect();
        for bits in 1..=8u32 {
            for n in [0, 1, 2, 7, 8, 9, 1000, 24007] {
                let mut out = vec![0xff; n];
                unpack_into(&data, bits, &mut out).unwrap();
                assert_eq!(
                    out,
                    reference(&data, n, bits as usize),
                    "bits {bits}, n {n}"
                );
            }
            for (skip, count) in [(0, 5), (1, 1), (3, 900), (23_999, 9), (24000, 1)] {
                let mut out = vec![0xff; count];
                unpack_range(&data, skip, count, bits, &mut out).unwrap();
                assert_eq!(
                    out,
                    reference(&data, skip + count, bits as usize)[skip..],
                    "bits {bits}"
                );
            }
        }
    }

    #[test]
    fn a_short_stream_is_an_error() {
        let mut out = [0u8; 9];
        assert!(unpack_into(&[], 4, &mut out).is_err());
        // Nine 4-bit fields need five bytes, so four are too few and five are enough.
        assert!(unpack_into(&[0u8; 4], 4, &mut out).is_err());
        assert!(unpack_into(&[0u8; 5], 4, &mut out).is_ok());
        assert!(unpack_into(&[0u8; 5], 0, &mut out).is_err());
        assert!(unpack_range(&[0u8; 4], 6, 2, 4, &mut out).is_ok());
        assert!(unpack_range(&[0u8; 4], 7, 2, 4, &mut out).is_err());
    }
}
