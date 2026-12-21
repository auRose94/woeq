//! The page curve record: a page's eight float16 knot values as 67, 73 or 35 bits, in the
//! place of the `y_knots` array. The format is waeq's `docs/curve-records.md`; this module
//! is its decoder as pure functions, so the GPU kernels' knot reconstruction has an oracle
//! of its own and the CPU decoder takes the same one over when it learns to read records.
//!
//! A record holds the float16 bits of the page's maximum M (the larger in magnitude of the
//! two tail knots), one bit saying the last knot holds M rather than the first, the other
//! tail's share of M in 256ths, the index of one of the tensor's curves, and the six inner
//! knots' differences from that curve in steps of 2^-s_k. Every knot it stands for is a
//! product exact in float32, rounded once to float16, ties to even; the eight then take a
//! running maximum, which is what makes a page monotone, and a knot that is zero is +0,
//! the pattern 0x0000, whichever way it got there. A decoder checks nothing beyond the
//! shapes: a record it did not write decodes to whatever the formulas give.

use crate::error::{Error, Result};
use half::f16;

/// The record layouts the format names: the width in bits, the curves of its table, and
/// the bits of one inner knot's residual. `kernels.hip` reads the same three widths.
pub const LAYOUTS: [Layout; 3] = [
    Layout {
        width: 67,
        curves: 64,
        inner_bits: 6,
    },
    Layout {
        width: 73,
        curves: 64,
        inner_bits: 7,
    },
    Layout {
        width: 35,
        curves: 1024,
        inner_bits: 0,
    },
];

/// The shape of one width of record: how wide, how many curves its table holds, and how
/// many bits an inner knot's difference from its curve keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub width: u32,
    pub curves: u32,
    pub inner_bits: u32,
}

impl Layout {
    /// The layout a meta's `curve_record` names, or none for a width the format does not.
    pub fn of(width: u64) -> Option<Layout> {
        LAYOUTS.iter().copied().find(|l| l.width as u64 == width)
    }

    /// Bits of a record's curve index: the width says everything about the layout.
    pub fn curve_bits(self) -> u32 {
        // 16 bits of maximum, 1 of end and 8 of tail; six residuals of `inner_bits` after.
        self.width - 25 - 6 * self.inner_bits
    }

    /// The bit the record of `page` begins at in the stream.
    pub fn at(self, page: usize) -> u64 {
        page as u64 * self.width as u64
    }
}

/// One page's record fields, as they lie in the bitstream, least significant bit first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageFields {
    /// The float16 bits of the page's maximum M; a written record keeps it 0 for a page
    /// whose M is 0, whose whole record is zeros.
    pub maximum: u16,
    /// The last knot holds M when set, the first when clear.
    pub end: bool,
    /// The other tail's magnitude as a share of M, in 256ths.
    pub tail: u8,
    /// The page's curve in the tensor's table.
    pub curve: u32,
    /// The six inner knots' differences from their curve, in steps, two's complement.
    pub residuals: [i16; 6],
}

/// The bytes a stream of `pages` records of `width` bits fills, as the container stores
/// the array: whole bytes, the last one's spare bits zero.
pub fn stream_bytes(pages: usize, width: u32) -> usize {
    (pages * width as usize).div_ceil(8)
}

/// A field of `width` bits at bit `at` of the stream, least significant bit first: the
/// three bytes its bits can span, shifted. Never called for a field the stream does not
/// hold, so a read past the last byte is one past what the field itself needs.
fn field(stream: &[u8], at: u64, width: u32) -> u32 {
    debug_assert!(width > 0 && width <= 16, "{width} bits");
    let byte = (at >> 3) as usize;
    let shift = (at & 7) as u32;
    let mut bytes = [0u8; 3];
    for (slot, read) in bytes.iter_mut().zip(byte..byte + 3) {
        if let Some(&value) = stream.get(read) {
            *slot = value;
        }
    }
    let window = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
    (window >> shift) & ((1 << width) - 1)
}

/// One page's record fields, from the bit position its record begins at.
fn fields_at(stream: &[u8], at: u64, layout: Layout) -> PageFields {
    let curve_bits = layout.curve_bits();
    let maximum = field(stream, at, 16) as u16;
    let end = field(stream, at + 16, 1) != 0;
    let tail = field(stream, at + 17, 8) as u8;
    let curve = field(stream, at + 25, curve_bits);
    let mut residuals = [0i16; 6];
    for (k, slot) in residuals.iter_mut().enumerate() {
        if layout.inner_bits == 0 {
            break;
        }
        let at = at + 25 + curve_bits as u64 + k as u64 * layout.inner_bits as u64;
        let raw = field(stream, at, layout.inner_bits) as i16;
        // Two's complement: past the code's halfway mark the value is negative.
        let half = (1 << (layout.inner_bits - 1)) as i16;
        *slot = if raw >= half {
            raw - (1 << layout.inner_bits) as i16
        } else {
            raw
        };
    }
    PageFields {
        maximum,
        end,
        tail,
        curve,
        residuals,
    }
}

/// One page's record fields, the page's record being the `page`th in the stream.
pub fn page_fields(stream: &[u8], page: usize, layout: Layout) -> PageFields {
    fields_at(stream, layout.at(page), layout)
}

/// The eight float16 knot values one page's record stands for, as bit patterns: the tails
/// from the maximum, the end and the share, the six inner knots from the curve's template
/// for them plus the residual in a step of the maximum; each rounded once to float16,
/// then the running maximum laid over the eight, then a knot that is zero +0.
///
/// `templates` is the tensor's `curve_templates`, `[curves, 6]` of int16, and `steps` its
/// `curve_steps`, six of uint8. A curve index past the table's, or a table of another
/// length than the layout's, is an error: the shapes are the one thing a decoder may ask.
pub fn page_knots(
    fields: &PageFields,
    templates: &[i16],
    steps: &[u8],
    layout: Layout,
) -> Result<[u16; 8]> {
    if templates.len() != layout.curves as usize * 6 {
        return Err(Error::Format(format!(
            "a {}-bit record reads a table of {} curves, given {} values of knots",
            layout.width,
            layout.curves,
            templates.len() / 6
        )));
    }
    if steps.len() != 6 {
        return Err(Error::Format(format!(
            "a {}-bit record reads six steps, given {}",
            layout.width,
            steps.len()
        )));
    }
    if fields.curve >= layout.curves {
        return Err(Error::Format(format!(
            "a {}-bit record names curve {}, past the {} its table holds",
            layout.width, fields.curve, layout.curves
        )));
    }
    let m = f16::from_bits(fields.maximum).to_f32();
    // The other tail: its share of M, signed away from the end that holds M, and +0 when
    // the share is 0. Every product here is exact in float32.
    let share = fields.tail as f32 * m * (1.0 / 256.0);
    let other = match (fields.tail, fields.end) {
        (0, _) => 0.0,
        (_, true) => -share,
        (_, false) => share,
    };
    let mut knots = [0.0f32; 8];
    knots[0] = if fields.end { other } else { -m };
    knots[7] = if fields.end { m } else { other };
    let row = &templates[fields.curve as usize * 6..][..6];
    for (k, slot) in knots[1..7].iter_mut().enumerate() {
        let whole = i32::from(row[k]) + i32::from(fields.residuals[k]);
        // 2^-step, as its float32 bits, the way the shaders make it; a written record
        // keeps its steps at most 12.
        let scale = f32::from_bits((127u32.wrapping_sub(u32::from(steps[k]))) << 23);
        *slot = m * whole as f32 * scale;
    }
    // Round once to float16, ties to even, then the running maximum: rounding to even is
    // monotone, so the bits are the same either way round it. A knot that is zero is +0
    // after it, whichever way it got there.
    let mut bits = [0u16; 8];
    let mut running = f16::from_f32(knots[0]);
    for (k, &value) in knots.iter().enumerate() {
        if k > 0 {
            let rounded = f16::from_f32(value);
            if rounded > running {
                running = rounded;
            }
        }
        bits[k] = if running.to_f32() == 0.0 {
            0
        } else {
            running.to_bits()
        };
    }
    Ok(bits)
}

/// Every page's knots of a tensor's record stream: float16 bit patterns, one row a page,
/// in the page's order, as waeq's `unpack_curve_records` gives them.
pub fn knot_bits(
    stream: &[u8],
    num_pages: usize,
    templates: &[i16],
    steps: &[u8],
    layout: Layout,
) -> Result<Vec<[u16; 8]>> {
    let needed = stream_bytes(num_pages, layout.width);
    if stream.len() < needed {
        return Err(Error::Format(format!(
            "the record stream holds {} bytes, fewer than the {needed} {} pages of {} bits need",
            stream.len(),
            num_pages,
            layout.width
        )));
    }
    let mut knots = Vec::with_capacity(num_pages);
    for page in 0..num_pages {
        knots.push(page_knots(
            &fields_at(stream, layout.at(page), layout),
            templates,
            steps,
            layout,
        )?);
    }
    Ok(knots)
}

#[cfg(test)]
mod tests {
    use super::{LAYOUTS, Layout, knot_bits, page_fields, page_knots, stream_bytes};
    use crate::error::Result;
    use serde_json::Value;

    /// The golden vectors waeq's rational oracle wrote (`tests/data/curve_record_golden.json`
    /// there, kept here beside the archives): over the three layouts, 211 pages of edge
    /// cases and random fields with the tables they read and the float16 knots they stand
    /// for, knot for knot.
    fn golden() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("golden")
            .join("curve_record.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("the golden pages"))
            .expect("the golden pages parse")
    }

    fn layout_of(case: &Value) -> Layout {
        let meta = &case["layout"];
        Layout {
            width: meta["width"].as_u64().expect("width") as u32,
            curves: meta["curves"].as_u64().expect("curves") as u32,
            inner_bits: meta["inner_bits"].as_u64().expect("inner bits") as u32,
        }
    }

    #[test]
    fn the_layouts_hold_together() {
        for layout in LAYOUTS {
            let bits = layout.curve_bits();
            assert!(bits > 0, "{layout:?}");
            assert_eq!(1u64 << bits, u64::from(layout.curves), "{layout:?}");
            assert_eq!(
                25 + bits + 6 * layout.inner_bits,
                layout.width,
                "{layout:?}"
            );
        }
        assert!(Layout::of(67).is_some());
        assert!(Layout::of(73).is_some());
        assert!(Layout::of(35).is_some());
        assert!(Layout::of(66).is_none());
        assert!(Layout::of(0).is_none());
    }

    #[test]
    fn the_bytes_a_stream_fills() {
        assert_eq!(stream_bytes(1, 67), 9);
        assert_eq!(stream_bytes(80, 67), 670);
        assert_eq!(stream_bytes(70, 73), 639);
        assert_eq!(stream_bytes(61, 35), 267);
        assert_eq!(stream_bytes(0, 67), 0);
    }

    /// The fields of every golden page, read back out of the stream the oracle packed:
    /// the reader's offsets and its two's complement against the fields the oracle wrote.
    #[test]
    fn the_golden_records_read_back_their_fields() {
        for case in golden()["cases"].as_array().expect("cases") {
            let layout = layout_of(case);
            let stream = hex(case["records"].as_str().expect("records"));
            let pages = case["pages"].as_array().expect("pages");
            for (page, want) in pages.iter().enumerate() {
                let got = page_fields(&stream, page, layout);
                assert_eq!(
                    u64::from(got.maximum),
                    want["maximum"].as_u64().unwrap(),
                    "{case:?} page {page}"
                );
                assert_eq!(
                    got.end,
                    want["end"].as_u64().unwrap() == 1,
                    "{case:?} page {page}"
                );
                assert_eq!(
                    u64::from(got.tail),
                    want["tail"].as_u64().unwrap(),
                    "{case:?} page {page}"
                );
                assert_eq!(
                    u64::from(got.curve),
                    want["curve"].as_u64().unwrap(),
                    "{case:?} page {page}"
                );
                let residuals: Vec<i16> = want["residuals"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| r.as_i64().unwrap() as i16)
                    .collect();
                assert_eq!(got.residuals, residuals[..], "{case:?} page {page}");
            }
        }
    }

    /// And the knots those fields stand for, float16 bit pattern for bit pattern.
    #[test]
    fn the_golden_pages_expand_to_the_golden_knots() -> Result<()> {
        for case in golden()["cases"].as_array().expect("cases") {
            let layout = layout_of(case);
            let stream = hex(case["records"].as_str().expect("records"));
            let templates: Vec<i16> = case["tables"]["templates"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap())
                .map(|v| v.as_i64().unwrap() as i16)
                .collect();
            let steps: Vec<u8> = case["tables"]["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            let got = knot_bits(
                &stream,
                case["pages"].as_array().unwrap().len(),
                &templates,
                &steps,
                layout,
            )?;
            let want = case["knots_float16_bits"].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{case:?}");
            for (page, row) in want.iter().enumerate() {
                let want: Vec<u16> = row
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|b| b.as_u64().unwrap() as u16)
                    .collect();
                assert_eq!(got[page], want[..], "{case:?} page {page}");
            }
        }
        Ok(())
    }

    /// A short stream, a table of another length and a curve past it are refused, so a
    /// malformed archive surfaces as an error rather than a panic.
    #[test]
    fn a_stream_that_does_not_hold_its_pages_is_refused() {
        let layout = Layout::of(67).unwrap();
        let stream = vec![0u8; stream_bytes(4, 67) - 1];
        let error = knot_bits(&stream, 4, &[0i16; 6 * 64], &[12u8; 6], layout).unwrap_err();
        assert!(error.to_string().contains("fewer than"), "{error}");
        let stream = vec![0u8; stream_bytes(1, 67)];
        let fields = page_fields(&stream, 0, layout);
        assert!(page_knots(&fields, &[0i16; 6 * 8], &[12u8; 6], layout).is_err());
        assert!(page_knots(&fields, &[0i16; 6 * 64], &[12u8; 2], layout).is_err());
        let curve_past = page_fields(&stream, 0, layout);
        let named = page_knots(&curve_past, &[0i16; 6 * 64], &[12u8; 6], layout);
        assert!(
            named.is_ok(),
            "a record of zeros names curve 0, which the table holds"
        );
    }

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).expect("hex"))
            .collect()
    }
}
