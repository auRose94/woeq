//! Looking a page's coordinates up in its table of levels, several at a time.
//!
//! A page's decode rounds each of its levels to the output dtype once, before any
//! coordinate is read, so a lookup can only pick one of the table's entries. The vector
//! path here picks the same entries as the loop that takes the coordinates one at a
//! time: a tensor is the same bits whichever path ran and on whichever CPU. Coordinates
//! of 4 and 6 bits whose elements are bfloat16 or float16 are taken 64 at a time with
//! AVX-512 where the CPU has the instructions; everything else goes one at a time.

/// How the coordinates of a page-coded blob are looked up in its tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// One coordinate at a time: the path every CPU has.
    Scalar,
    /// 64 at a time with AVX-512: 4- or 6-bit coordinates into bfloat16 or float16.
    Avx512,
}

impl Lookup {
    /// The path for coordinates of `bits` bits whose table is written as elements of
    /// `element_size` bytes.
    pub fn for_page(bits: u32, element_size: usize) -> Lookup {
        if matches!(bits, 4 | 6) && element_size == 2 && has_the_instructions() {
            Lookup::Avx512
        } else {
            Lookup::Scalar
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn has_the_instructions() -> bool {
    use std::sync::OnceLock;

    static YES: OnceLock<bool> = OnceLock::new();
    *YES.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("avx512vbmi2")
    })
}

#[cfg(not(target_arch = "x86_64"))]
fn has_the_instructions() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
pub use wide::gather16;

#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;

    /// For each of the 64 coordinates of a block of 4-bit fields, the byte of a register
    /// that holds them: the low nibbles of the block's 32 bytes, then its high nibbles.
    const LOW_NIBBLES_THEN_HIGH: [u8; 64] = {
        let mut places = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            places[i] = if i % 2 == 0 { i / 2 } else { 32 + i / 2 } as u8;
            i += 1;
        }
        places
    };

    /// For each byte of a register that holds two 3-byte groups to a 64-bit lane, the byte
    /// of the block's 48 packed bytes it comes from.
    const TWO_GROUPS_A_LANE: [u8; 64] = {
        let mut places = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            let (lane, byte) = (i / 8, i % 8);
            places[i] = if byte < 6 { (lane * 6 + byte) as u8 } else { 0 };
            i += 1;
        }
        places
    };

    /// For each of the eight 6-bit coordinates of such a lane, the bit they start at.
    const COORDINATE_STARTS: [u8; 64] = {
        let mut starts = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            starts[i] = ((i % 8) * 6) as u8;
            i += 1;
        }
        starts
    };

    /// Write into `out` the 16-bit elements that a page's coordinates pick from `table`.
    ///
    /// `packed` is the page's coordinate stream from its first byte. Its first `out.len()`
    /// coordinates are taken, 64 at a time while they last and then one at a time.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512 F, BW, VBMI and VBMI2, which [super::Lookup::for_page] checks
    /// before it names this path. `E` is two bytes wide; `levels` is 16 or 64 with `bits`
    /// 4 or 6; `table` holds `levels` entries; and `packed` holds the `out.len()`
    /// coordinates from its first byte, with every byte this function reads inside it.
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
    pub unsafe fn gather16<E: Copy>(
        table: &[E],
        levels: usize,
        bits: u32,
        packed: &[u8],
        out: &mut [E],
    ) {
        debug_assert_eq!(std::mem::size_of::<E>(), 2);
        debug_assert!(matches!((levels, bits), (16, 4) | (64, 6)));
        debug_assert!(table.len() >= levels);
        let count = out.len();
        // The table's low 32 levels in one register and, where there are, the high 32 in
        // another: as many as a word permute indexes at once. A table of 16 is read no
        // further than its end, and its upper half is never indexed.
        let wide = levels == 64;
        let low = if wide {
            unsafe { _mm512_loadu_si512(table.as_ptr().cast()) }
        } else {
            unsafe { _mm512_maskz_loadu_epi16(0xffff, table.as_ptr().cast()) }
        };
        let high = if wide {
            unsafe { _mm512_loadu_si512(table.as_ptr().add(32).cast()) }
        } else {
            low
        };
        let level_mask = _mm512_set1_epi16(levels as i16 - 1);
        let thirty_two = _mm512_set1_epi16(32);
        let bytes_a_block = match bits {
            4 => 32,
            _ => 48,
        };
        let (blocks, tail) = (count / 64, count % 64);
        let mut source = packed.as_ptr();
        let mut target = out.as_mut_ptr();
        for _ in 0..blocks {
            let fields = unsafe { expand(source, bits) };
            // The block's low 32 coordinates as words, then its high 32.
            for indices in [
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(fields)),
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(fields, 1)),
            ] {
                let index = _mm512_and_si512(indices, level_mask);
                // A word permute reads the low five bits of each index: coordinate c picks
                // entry c of the low half, or c - 32 of the high half where bit five is set.
                let from_low = _mm512_permutexvar_epi16(index, low);
                let picked = if wide {
                    let from_high = _mm512_test_epi16_mask(index, thirty_two);
                    _mm512_mask_mov_epi16(
                        from_low,
                        from_high,
                        _mm512_permutexvar_epi16(index, high),
                    )
                } else {
                    from_low
                };
                unsafe { _mm512_storeu_si512(target.cast(), picked) };
                target = unsafe { target.add(32) };
            }
            source = unsafe { source.add(bytes_a_block) };
        }
        for k in 0..tail {
            let index = super::coordinate(packed, blocks * 64 + k, bits) as usize & (levels - 1);
            unsafe { target.add(k).write(table[index]) };
        }
    }

    /// The 64 coordinates of one block of a page's stream, one to a byte and in order.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512 F, BW, VBMI and VBMI2; `bits` is 4 or 6 and `source` holds the
    /// block's 32 or 48 bytes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
    unsafe fn expand(source: *const u8, bits: u32) -> __m512i {
        if bits == 4 {
            let bytes = unsafe { _mm256_loadu_si256(source.cast()) };
            let nibble = _mm256_set1_epi8(0x0f);
            // The low nibble of a byte is an even coordinate and its high nibble an odd
            // one. The shift moves within each byte only: the four bits it lets into a
            // byte from its neighbour are the ones the mask takes off.
            let low = _mm256_and_si256(bytes, nibble);
            let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble);
            let halves = _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1);
            _mm512_permutexvar_epi8(
                unsafe { _mm512_loadu_si512(LOW_NIBBLES_THEN_HIGH.as_ptr().cast()) },
                halves,
            )
        } else {
            // 48 bytes are 16 groups of three that hold four coordinates each. They are
            // placed two groups to a 64-bit lane, and every coordinate is cut out of its
            // lane as the eight bits that start where the coordinate does; the mask keeps
            // the six that are the coordinate's.
            let bytes = unsafe { _mm512_maskz_loadu_epi8(0x0000_ffff_ffff_ffff, source.cast()) };
            let lanes = _mm512_permutexvar_epi8(
                unsafe { _mm512_loadu_si512(TWO_GROUPS_A_LANE.as_ptr().cast()) },
                bytes,
            );
            let windows = _mm512_multishift_epi64_epi8(
                unsafe { _mm512_loadu_si512(COORDINATE_STARTS.as_ptr().cast()) },
                lanes,
            );
            _mm512_and_si512(windows, _mm512_set1_epi8(63))
        }
    }
}

/// Coordinate `i` of a stream of 4- or 6-bit fields, read one at a time: the block's
/// last few, and the reading the vector path is held to.
#[cfg(target_arch = "x86_64")]
fn coordinate(packed: &[u8], i: usize, bits: u32) -> u8 {
    let bit = i * bits as usize;
    let byte = bit >> 3;
    // A field of at most 8 bits that starts in one byte ends no later than the next.
    let window =
        u16::from(packed[byte]) | u16::from(packed.get(byte + 1).copied().unwrap_or(0)) << 8;
    ((window >> (bit & 7)) & ((1 << bits) - 1)) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_two_byte_elements_of_four_or_six_bits_take_the_vector_path() {
        let here = has_the_instructions();
        assert_eq!(Lookup::for_page(4, 2) == Lookup::Avx512, here);
        assert_eq!(Lookup::for_page(6, 2) == Lookup::Avx512, here);
        for (bits, element_size) in [
            (1, 2),
            (2, 2),
            (3, 2),
            (5, 2),
            (7, 2),
            (8, 2),
            (4, 4),
            (6, 4),
            (4, 8),
        ] {
            assert_eq!(Lookup::for_page(bits, element_size), Lookup::Scalar);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_vector_lookup_picks_what_the_loop_picks() {
        /// A small xorshift, so that the test needs no random number crate.
        struct Noise(u64);

        impl Noise {
            fn byte(&mut self) -> u8 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 as u8
            }
        }

        if !has_the_instructions() {
            eprintln!("this CPU has not the instructions the vector path needs");
            return;
        }
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for (bits, levels) in [(4, 16), (6, 64)] {
            let table: Vec<u16> = (0..levels)
                .map(|_| u16::from_be_bytes([noise.byte(), noise.byte()]))
                .collect();
            for count in 0..=200 {
                let packed: Vec<u8> = (0..count * bits as usize / 8 + 8)
                    .map(|_| noise.byte())
                    .collect();
                let mut quick = vec![0u16; count];
                let mut slow = vec![0u16; count];
                for (k, slot) in slow.iter_mut().enumerate() {
                    *slot = table[coordinate(&packed, k, bits) as usize];
                }
                // SAFETY: this CPU has the instructions; the table, the stream and the
                // output are what the contract asks for.
                unsafe { gather16(&table, levels, bits, &packed, &mut quick) };
                assert_eq!(quick, slow, "{bits} bits, {count} coordinates");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_coordinate_read_one_at_a_time_is_the_field_the_stream_holds() {
        // 4 bits: 0x21 holds 1 then 2. 6 bits: 0x21 0x43 0x65 holds 0x21, 0x0c, 0x14, 0x19.
        assert_eq!(coordinate(&[0x21], 0, 4), 1);
        assert_eq!(coordinate(&[0x21], 1, 4), 2);
        assert_eq!(coordinate(&[0x21, 0x43, 0x65], 0, 6), 0x21);
        assert_eq!(coordinate(&[0x21, 0x43, 0x65], 1, 6), 0x0c);
        assert_eq!(coordinate(&[0x21, 0x43, 0x65], 2, 6), 0x14);
        assert_eq!(coordinate(&[0x21, 0x43, 0x65], 3, 6), 0x19);
    }
}
