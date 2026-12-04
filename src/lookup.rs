//! Looking a page's coordinates up in its table of levels, several at a time.
//!
//! A page's decode rounds each of its levels to the output dtype once, before any
//! coordinate is read, so a lookup can only pick one of the table's entries. The vector
//! paths here pick the same entries as the loop that takes the coordinates one at a
//! time: a tensor is the same bits whichever path ran and on whichever CPU. Coordinates
//! of 4 and 6 bits whose elements are bfloat16 or float16 are taken many at a time with
//! whatever the CPU has: 64 at a time with AVX-512, 32 with AVX2, 16 with NEON; a CPU
//! with none of them, and every other width and dtype, goes one at a time.

/// How the coordinates of a page-coded blob are looked up in its tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// One coordinate at a time: the path every CPU has.
    Scalar,
    /// 64 at a time with AVX-512: 4- or 6-bit coordinates into bfloat16 or float16.
    Avx512,
    /// 32 at a time with AVX2, on the x86-64 CPUs that have it and no AVX-512
    /// (Intel's 12th to 14th generations, Zen 2 and 3).
    Avx2,
    /// 16 at a time with NEON, which every arm64 CPU has.
    Neon,
}

impl Lookup {
    /// The path for coordinates of `bits` bits whose table is written as elements of
    /// `element_size` bytes: the quickest the CPU has, and `Scalar` if it has none.
    pub fn for_page(bits: u32, element_size: usize) -> Lookup {
        // A CPU of another kind than the two below reads everything one at a time.
        let _ = (bits, element_size);
        #[cfg(target_arch = "x86_64")]
        if matches!(bits, 4 | 6) && element_size == 2 {
            return x86::best();
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(bits, 4 | 6)
            && element_size == 2
            && std::env::var("WOEQ_LOOKUP").as_deref() != Ok("scalar")
        {
            return Lookup::Neon;
        }
        Lookup::Scalar
    }

    /// Look `out.len()` coordinates of `packed` up in `table` and write what they pick to
    /// `out`, on this path; whether the path took them (false for `Scalar`, which the
    /// caller then reads one at a time).
    ///
    /// # Safety
    ///
    /// `self` is what [`Lookup::for_page`] returned for `levels` levels of `bits` bits
    /// written as elements of `E`, `E` is two bytes wide, `table` holds `levels` entries,
    /// and `packed` holds the `out.len()` coordinates from its first byte.
    pub unsafe fn gather16<E: Copy>(
        self,
        table: &[E],
        levels: usize,
        bits: u32,
        packed: &[u8],
        out: &mut [E],
    ) -> bool {
        let _ = (&table, &levels, &bits, &packed, &out);
        // SAFETY: the contract above is each path's own.
        match self {
            #[cfg(target_arch = "x86_64")]
            Lookup::Avx512 => {
                unsafe { wide::gather16(table, levels, bits, packed, out) };
                true
            }
            #[cfg(target_arch = "x86_64")]
            Lookup::Avx2 => {
                unsafe { avx2::gather16(table, levels, bits, packed, out) };
                true
            }
            #[cfg(target_arch = "aarch64")]
            Lookup::Neon => {
                unsafe { neon::gather16(table, levels, bits, packed, out) };
                true
            }
            _ => false,
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Lookup;
    use std::sync::OnceLock;

    /// AVX-512 F, BW, VBMI and VBMI2: what the 64-wide lookup takes.
    pub fn has_the_instructions() -> bool {
        static YES: OnceLock<bool> = OnceLock::new();
        *YES.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512vbmi2")
        })
    }

    /// AVX2: what the 32-wide lookup takes.
    pub fn has_avx2() -> bool {
        static YES: OnceLock<bool> = OnceLock::new();
        *YES.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }

    /// The quickest path the CPU has, unless `WOEQ_LOOKUP` names one to take instead
    /// (`scalar`, `avx2` or `avx512`): for timing a path on a CPU that has a quicker one.
    pub fn best() -> Lookup {
        let forced = std::env::var("WOEQ_LOOKUP").unwrap_or_default();
        match forced.as_str() {
            "scalar" => return Lookup::Scalar,
            "avx2" if has_avx2() => return Lookup::Avx2,
            "avx512" if has_the_instructions() => return Lookup::Avx512,
            _ => {}
        }
        if has_the_instructions() {
            Lookup::Avx512
        } else if has_avx2() {
            Lookup::Avx2
        } else {
            Lookup::Scalar
        }
    }
}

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

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Four groups of three bytes of a 16-byte lane, each in a dword with its top byte
    /// zeroed: sixteen 6-bit coordinates as four values of 24 bits.
    const GROUPS: [u8; 16] = [0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80];

    /// For a register with a byte at every dword's low end: each of the lane's four
    /// dwords' byte, at the even places; the odd ones are zeroed.
    const AT_EVEN: [u8; 32] = {
        let mut places = [0x80u8; 32];
        let mut i = 0;
        while i < 8 {
            places[i] = (2 * i) as u8;
            places[16 + i] = (2 * i) as u8;
            i += 2;
        }
        places
    };

    /// The same at the odd places.
    const AT_ODD: [u8; 32] = {
        let mut places = [0x80u8; 32];
        let mut i = 1;
        while i < 8 {
            places[i] = (2 * (i - 1)) as u8;
            places[16 + i] = (2 * (i - 1)) as u8;
            i += 2;
        }
        places
    };

    /// Sixteen entries of a table of 16-bit elements as a byte lookup reads them: the low
    /// byte of each entry in both lanes, and the high byte of each.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2; `first` holds sixteen entries.
    #[target_feature(enable = "avx2")]
    unsafe fn halves(first: *const u8) -> (__m256i, __m256i) {
        // The low byte of an entry is at an even offset. The bytes beyond eight are
        // never looked at and are set to zero.
        const EVEN: [u8; 16] = [
            0, 2, 4, 6, 8, 10, 12, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
        ];
        const ODD: [u8; 16] = [
            1, 3, 5, 7, 9, 11, 13, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
        ];
        let (even, odd) = unsafe {
            (
                _mm_loadu_si128(EVEN.as_ptr().cast()),
                _mm_loadu_si128(ODD.as_ptr().cast()),
            )
        };
        let (a, b) = unsafe {
            (
                _mm_loadu_si128(first.cast()),
                _mm_loadu_si128(first.add(16).cast()),
            )
        };
        let low = _mm_unpacklo_epi64(_mm_shuffle_epi8(a, even), _mm_shuffle_epi8(b, even));
        let high = _mm_unpacklo_epi64(_mm_shuffle_epi8(a, odd), _mm_shuffle_epi8(b, odd));
        (_mm256_set_m128i(low, low), _mm256_set_m128i(high, high))
    }

    /// Eight groups of three bytes from `source`: the first four in the low lane and the
    /// next four in the high lane, each group in a dword with its top byte zeroed.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2; `source` holds the groups' 24 bytes, and 28 when `last` is false.
    #[target_feature(enable = "avx2")]
    unsafe fn groups(source: *const u8, last: bool) -> __m256i {
        let second = unsafe {
            if last {
                // The groups end the stream, and the last dword is not read past.
                _mm_maskload_epi32(source.add(12).cast(), _mm_set_epi32(0, -1, -1, -1))
            } else {
                _mm_loadu_si128(source.add(12).cast())
            }
        };
        _mm256_set_m128i(second, unsafe { _mm_loadu_si128(source.cast()) })
    }

    /// The 32 coordinates of eight groups, in order, one to a byte.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn coordinates(groups: __m256i) -> __m256i {
        let (patterns, even, odd) = unsafe {
            (
                _mm256_broadcastsi128_si256(_mm_loadu_si128(GROUPS.as_ptr().cast())),
                _mm256_loadu_si256(AT_EVEN.as_ptr().cast()),
                _mm256_loadu_si256(AT_ODD.as_ptr().cast()),
            )
        };
        // Every group as a 24-bit value; its four coordinates are cuts of it.
        let values = _mm256_shuffle_epi8(groups, patterns);
        let sixty_three = _mm256_set1_epi32(63);
        let c0 = _mm256_and_si256(values, sixty_three);
        let c1 = _mm256_and_si256(_mm256_srli_epi32(values, 6), sixty_three);
        let c2 = _mm256_and_si256(_mm256_srli_epi32(values, 12), sixty_three);
        let c3 = _mm256_srli_epi32(values, 18);
        // The lane's four groups as pairs, the first two coordinates of a group and then
        // its last two; the pairs are then interleaved by words into the groups' order.
        let first = _mm256_or_si256(_mm256_shuffle_epi8(c0, even), _mm256_shuffle_epi8(c1, odd));
        let last = _mm256_or_si256(_mm256_shuffle_epi8(c2, even), _mm256_shuffle_epi8(c3, odd));
        _mm256_unpacklo_epi16(first, last)
    }

    /// The low bytes, or with `which` 1 the high bytes, of the entries that `indices`
    /// pick from four tables of sixteen entries each.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn bytes(tables: &[(__m256i, __m256i); 4], which: usize, indices: __m256i) -> __m256i {
        // A byte shuffle looks sixteen entries up in each lane, so each group of
        // sixteen is asked and the bits above the fourth choose among them.
        let at = |g: usize| {
            _mm256_shuffle_epi8(if which == 0 { tables[g].0 } else { tables[g].1 }, indices)
        };
        let fourth = _mm256_slli_epi16(_mm256_and_si256(indices, _mm256_set1_epi8(0x10)), 3);
        let half = _mm256_slli_epi16(_mm256_and_si256(indices, _mm256_set1_epi8(0x20)), 2);
        let pick = |a: __m256i, b: __m256i, mask: __m256i| _mm256_blendv_epi8(a, b, mask);
        pick(pick(at(0), at(1), fourth), pick(at(2), at(3), fourth), half)
    }

    /// Write to `target` the 32 elements that `indices` pick from the tables, in order;
    /// where the next 32 go.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2; the tables are of one group of sixteen entries or of four; `E`
    /// is two bytes wide; `target` holds 32 elements.
    #[target_feature(enable = "avx2")]
    unsafe fn lookup32<E: Copy>(
        tables: &[(__m256i, __m256i)],
        indices: __m256i,
        target: *mut E,
    ) -> *mut E {
        let (low, high) = if let [(low, high)] = tables {
            (
                _mm256_shuffle_epi8(*low, indices),
                _mm256_shuffle_epi8(*high, indices),
            )
        } else {
            let four = [tables[0], tables[1], tables[2], tables[3]];
            unsafe { (bytes(&four, 0, indices), bytes(&four, 1, indices)) }
        };
        // Words from the low bytes and the high bytes: the lanes' first eight indices,
        // then their second eight.
        let even = _mm256_unpacklo_epi8(low, high);
        let odd = _mm256_unpackhi_epi8(low, high);
        unsafe {
            _mm256_storeu_si256(target.cast(), _mm256_permute2x128_si256(even, odd, 0x20));
            _mm256_storeu_si256(
                target.add(16).cast(),
                _mm256_permute2x128_si256(even, odd, 0x31),
            );
        }
        unsafe { target.add(32) }
    }

    /// Write into `out` the 16-bit elements that a page's coordinates pick from `table`.
    ///
    /// `packed` is the page's coordinate stream from its first byte. Its first `out.len()`
    /// coordinates are taken, 32 at a time while they last and then one at a time.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2, which [super::Lookup::for_page] checks before it names this
    /// path. `E` is two bytes wide; `levels` is 16 or 64 with `bits` 4 or 6; `table`
    /// holds `levels` entries; and `packed` holds the `out.len()` coordinates from its
    /// first byte.
    #[target_feature(enable = "avx2")]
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
        let base = table.as_ptr().cast::<u8>();
        let tables: Vec<(__m256i, __m256i)> = (0..levels / 16)
            .map(|g| unsafe { halves(base.add(32 * g)) })
            .collect();
        let count = out.len();
        let end = unsafe { packed.as_ptr().add(packed.len()) } as usize;
        let mut source = packed.as_ptr();
        let mut target = out.as_mut_ptr();
        // A block holds 64 coordinates: 32 bytes of nibbles, or 48 in sixteen groups of
        // three, taken as two halves of eight.
        let bytes_a_block = if bits == 4 { 32 } else { 48 };
        let (blocks, tail) = (count / 64, count % 64);
        for _ in 0..blocks {
            let coordinates: [__m256i; 2] = if bits == 4 {
                let bytes = unsafe { _mm256_loadu_si256(source.cast()) };
                let nibble = _mm256_set1_epi8(0x0f);
                // The low nibble of a byte is an even coordinate and its high nibble the
                // odd one after it, so the two are interleaved back into the stream's order.
                let low = _mm256_and_si256(bytes, nibble);
                let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble);
                let even = _mm256_unpacklo_epi8(low, high);
                let odd = _mm256_unpackhi_epi8(low, high);
                [
                    _mm256_permute2x128_si256(even, odd, 0x20),
                    _mm256_permute2x128_si256(even, odd, 0x31),
                ]
            } else {
                let mut halves = [_mm256_setzero_si256(); 2];
                for (half, slot) in halves.iter_mut().enumerate() {
                    let at = unsafe { source.add(24 * half) };
                    // The second load of the last half would read past the stream.
                    let last = at as usize + 28 > end;
                    *slot = unsafe { coordinates(groups(at, last)) };
                }
                halves
            };
            for indices in coordinates {
                target = unsafe { lookup32(&tables, indices, target) };
            }
            source = unsafe { source.add(bytes_a_block) };
        }
        for k in 0..tail {
            let index = super::coordinate(packed, blocks * 64 + k, bits) as usize & (levels - 1);
            unsafe { target.add(k).write(table[index]) };
        }
    }
}

/// Coordinate `i` of a stream of 4- or 6-bit fields, read one at a time: the block's
/// last few, and the reading the vector path is held to.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn coordinate(packed: &[u8], i: usize, bits: u32) -> u8 {
    let bit = i * bits as usize;
    let byte = bit >> 3;
    // A field of at most 8 bits that starts in one byte ends no later than the next.
    let window =
        u16::from(packed[byte]) | u16::from(packed.get(byte + 1).copied().unwrap_or(0)) << 8;
    ((window >> (bit & 7)) & ((1 << bits) - 1)) as u8
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// Four groups of three bytes of a 16-byte lane, each in a dword with its top byte
    /// zeroed: sixteen 6-bit coordinates as four values of 24 bits.
    const GROUPS: [u8; 16] = [0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80];

    /// From two registers with a byte at every dword's low end, each of the four
    /// dwords' pair, the first register's byte and then the second's; the rest is zero.
    const PAIRS: [u8; 16] = [
        0, 16, 4, 20, 8, 24, 12, 28, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ];

    /// Sixteen entries of a table of 16-bit elements as a byte lookup reads them: the low
    /// byte of each entry, and the high byte of each.
    ///
    /// # Safety
    ///
    /// `first` holds sixteen entries.
    #[target_feature(enable = "neon")]
    unsafe fn halves(first: *const u8) -> (uint8x16_t, uint8x16_t) {
        let (a, b) = unsafe { (vld1q_u8(first), vld1q_u8(first.add(16))) };
        // The low byte of an entry is at an even offset.
        let (a_split, b_split) = (vuzpq_u8(a, a), vuzpq_u8(b, b));
        (
            vcombine_u8(vget_low_u8(a_split.0), vget_low_u8(b_split.0)),
            vcombine_u8(vget_low_u8(a_split.1), vget_low_u8(b_split.1)),
        )
    }

    /// The sixteen coordinates of four groups, in order, one to a byte.
    ///
    /// # Safety
    ///
    /// The CPU has NEON.
    #[target_feature(enable = "neon")]
    unsafe fn coordinates(bytes: uint8x16_t) -> uint8x16_t {
        let (patterns, pairs) = unsafe { (vld1q_u8(GROUPS.as_ptr()), vld1q_u8(PAIRS.as_ptr())) };
        // Every group as a 24-bit value; its four coordinates are cuts of it.
        let values = vqtbl1q_u8(bytes, patterns);
        let words = vreinterpretq_u32_u8(values);
        let sixty_three = vdupq_n_u8(63);
        let c0 = vandq_u8(values, sixty_three);
        let c1 = vandq_u8(vreinterpretq_u8_u32(vshrq_n_u32(words, 6)), sixty_three);
        let c2 = vandq_u8(vreinterpretq_u8_u32(vshrq_n_u32(words, 12)), sixty_three);
        let c3 = vreinterpretq_u8_u32(vshrq_n_u32(words, 18));
        // The four groups as pairs, the first two coordinates of a group and then its
        // last two; the pairs are then interleaved by words into the groups' order.
        let first = vreinterpretq_u16_u8(vqtbl2q_u8(uint8x16x2_t(c0, c1), pairs));
        let last = vreinterpretq_u16_u8(vqtbl2q_u8(uint8x16x2_t(c2, c3), pairs));
        let (even, odd) = (vzip1q_u16(first, last), vzip2q_u16(first, last));
        let (even, odd) = (vreinterpretq_u8_u16(even), vreinterpretq_u8_u16(odd));
        vcombine_u8(vget_low_u8(even), vget_low_u8(odd))
    }

    /// Write to `target` the 16 elements that `indices` pick from the tables, in order;
    /// where the next 16 go.
    ///
    /// # Safety
    ///
    /// The CPU has NEON; the tables are of one group of sixteen entries or of four; `E`
    /// is two bytes wide; `target` holds 16 elements.
    #[target_feature(enable = "neon")]
    unsafe fn lookup16<E: Copy>(
        tables: &[(uint8x16_t, uint8x16_t)],
        indices: uint8x16_t,
        target: *mut E,
    ) -> *mut E {
        let (low, high) = if let [(low, high)] = tables {
            (vqtbl1q_u8(*low, indices), vqtbl1q_u8(*high, indices))
        } else {
            // A table lookup reads sixteen entries, so the groups of sixteen are asked
            // two at a time and the fifth bit of the coordinate chooses between them.
            let near = vandq_u8(indices, vdupq_n_u8(31));
            let far = vaddq_u8(near, vdupq_n_u8(32));
            let upper = vshlq_n_u8(vandq_u8(indices, vdupq_n_u8(0x20)), 2);
            let lows = uint8x16x4_t(tables[0].0, tables[1].0, tables[2].0, tables[3].0);
            let highs = uint8x16x4_t(tables[0].1, tables[1].1, tables[2].1, tables[3].1);
            (
                vbslq_u8(upper, vqtbl4q_u8(lows, far), vqtbl4q_u8(lows, near)),
                vbslq_u8(upper, vqtbl4q_u8(highs, far), vqtbl4q_u8(highs, near)),
            )
        };
        // Words from the low bytes and the high bytes: the first eight indices, then the
        // second eight.
        unsafe {
            vst1q_u8(target.cast(), vzip1q_u8(low, high));
            vst1q_u8(target.add(8).cast(), vzip2q_u8(low, high));
        }
        unsafe { target.add(16) }
    }

    /// Write into `out` the 16-bit elements that a page's coordinates pick from `table`.
    ///
    /// `packed` is the page's coordinate stream from its first byte. Its first `out.len()`
    /// coordinates are taken, 16 at a time while they last and then one at a time.
    ///
    /// # Safety
    ///
    /// The CPU has NEON, which every arm64 CPU does and [super::Lookup::for_page] checks
    /// for. `E` is two bytes wide; `levels` is 16 or 64 with `bits` 4 or 6; `table` holds
    /// `levels` entries; and `packed` holds the `out.len()` coordinates from its first
    /// byte.
    #[target_feature(enable = "neon")]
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
        let base = table.as_ptr().cast::<u8>();
        let tables: Vec<(uint8x16_t, uint8x16_t)> = (0..levels / 16)
            .map(|g| unsafe { halves(base.add(32 * g)) })
            .collect();
        let count = out.len();
        let end = unsafe { packed.as_ptr().add(packed.len()) } as usize;
        let mut source = packed.as_ptr();
        let mut target = out.as_mut_ptr();
        if bits == 4 {
            // 16 bytes hold 32 nibbles: the low ones are the first 16 coordinates.
            let (blocks, tail) = (count / 32, count % 32);
            for _ in 0..blocks {
                let bytes = unsafe { vld1q_u8(source) };
                let nibble = vdupq_n_u8(0x0f);
                // The low nibble of a byte is an even coordinate and its high nibble the
                // odd one after it: the two are zipped back into the stream's order.
                let (low, high) = (vandq_u8(bytes, nibble), vshrq_n_u8(bytes, 4));
                for indices in [vzip1q_u8(low, high), vzip2q_u8(low, high)] {
                    target = unsafe { lookup16(&tables, indices, target) };
                }
                source = unsafe { source.add(16) };
            }
            for k in 0..tail {
                let index =
                    super::coordinate(packed, blocks * 32 + k, bits) as usize & (levels - 1);
                unsafe { target.add(k).write(table[index]) };
            }
        } else {
            // 48 bytes are sixteen groups of three: four lanes of four groups.
            let (blocks, tail) = (count / 64, count % 64);
            for _ in 0..blocks {
                for lane in 0..4 {
                    let at = unsafe { source.add(12 * lane) };
                    // The last lane of the last block ends with the stream, and its last
                    // four bytes are read four at a time, not eight.
                    let bytes = unsafe {
                        if at as usize + 16 > end {
                            vcombine_u8(
                                vld1_u8(at),
                                vreinterpret_u8_u32(vld1_dup_u32(at.add(8).cast())),
                            )
                        } else {
                            vld1q_u8(at)
                        }
                    };
                    target = unsafe { lookup16(&tables, coordinates(bytes), target) };
                }
                source = unsafe { source.add(48) };
            }
            for k in 0..tail {
                let index =
                    super::coordinate(packed, blocks * 64 + k, bits) as usize & (levels - 1);
                unsafe { target.add(k).write(table[index]) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_two_byte_elements_of_four_or_six_bits_take_the_quickest_path() {
        let quickest = Lookup::for_page(4, 2);
        eprintln!(
            "this CPU takes {quickest:?} for 4- and 6-bit coordinates into two-byte elements"
        );
        assert_eq!(Lookup::for_page(6, 2), quickest);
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

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    /// A small xorshift, so that the tests need no random number crate.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    struct Noise(u64);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    impl Noise {
        fn byte(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 as u8
        }
    }

    /// Hold a kernel to the loop: for 4 and 6 bits, a random stream of every length up
    /// to 200 coordinates, in a buffer that ends where the stream does, so that a kernel
    /// reading past a full block's bytes reads out of bounds.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn against_the_loop(name: &str, gather: impl Fn(&[u16], usize, u32, &[u8], &mut [u16])) {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for (bits, levels) in [(4, 16), (6, 64)] {
            let table: Vec<u16> = (0..levels)
                .map(|_| u16::from_be_bytes([noise.byte(), noise.byte()]))
                .collect();
            for count in 0..=200 {
                let packed: Vec<u8> = (0..(count * bits as usize).div_ceil(8))
                    .map(|_| noise.byte())
                    .collect();
                let mut quick = vec![0u16; count];
                let mut slow = vec![0u16; count];
                for (k, slot) in slow.iter_mut().enumerate() {
                    *slot = table[coordinate(&packed, k, bits) as usize];
                }
                gather(&table, levels, bits, &packed, &mut quick);
                assert_eq!(quick, slow, "{bits} bits, {count} coordinates");
            }
        }
        eprintln!("the {name} lookup picks what the loop picks: 4 and 6 bits, every length to 200");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx512_lookup_picks_what_the_loop_picks() {
        if !x86::has_the_instructions() {
            eprintln!("this CPU has not the instructions the AVX-512 lookup needs");
            return;
        }
        against_the_loop("AVX-512", |table, levels, bits, packed, out| {
            // SAFETY: this CPU has the instructions; the table, the stream and the
            // output are what the contract asks for.
            unsafe { wide::gather16(table, levels, bits, packed, out) }
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_lookup_picks_what_the_loop_picks() {
        if !x86::has_avx2() {
            eprintln!("this CPU has not AVX2");
            return;
        }
        against_the_loop("AVX2", |table, levels, bits, packed, out| {
            // SAFETY: this CPU has AVX2; the table, the stream and the output are what
            // the contract asks for.
            unsafe { avx2::gather16(table, levels, bits, packed, out) }
        });
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_lookup_picks_what_the_loop_picks() {
        against_the_loop("NEON", |table, levels, bits, packed, out| {
            // SAFETY: every arm64 CPU has NEON; the table, the stream and the output
            // are what the contract asks for.
            unsafe { neon::gather16(table, levels, bits, packed, out) }
        });
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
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
