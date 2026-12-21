//! The page-coded tensors of the golden archive: where they lie is where the decoder reads.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use woeq::bits;
use woeq::container::{Archive, EntryKind};
use woeq::decode::{DecodeOptions, decode_named, tensor_shape};
use woeq::dtype::OutDtype;
use woeq::pages::page_tensors;

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join(name)
}

#[test]
fn every_page_tensor_lies_where_the_decoder_reads_it() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let set = page_tensors(&archive).unwrap();
    assert!(!set.tensors.is_empty());
    let payload_bytes = archive.manifest().payload_bytes;
    let mut names = BTreeSet::new();
    for (index, t) in set.tensors.iter().enumerate() {
        assert!(names.insert(t.name.as_str()), "{} twice", t.name);
        assert_eq!(
            t.shape,
            tensor_shape(&archive, &t.name).unwrap(),
            "{}",
            t.name
        );
        assert_eq!(t.rows() * t.cols(), t.numel(), "{}", t.name);
        // Enough pages for every element, and none to spare.
        assert!(
            (t.num_pages - 1) * t.page_size < t.numel() as usize
                && t.numel() as usize <= t.num_pages * t.page_size,
            "{}: {} pages of {} for {} elements",
            t.name,
            t.num_pages,
            t.page_size,
            t.numel()
        );
        assert_eq!(
            t.y_knots.shape,
            [t.num_pages as u64, t.knots as u64],
            "{}",
            t.name
        );
        assert_eq!(
            t.y_knots.length,
            (t.num_pages * t.knots * 2) as u64,
            "{}",
            t.name
        );
        assert!(
            t.packed_idx.length >= bits::packed_len(t.num_pages * t.page_size, t.bits) as u64,
            "{}",
            t.name
        );
        for array in [&t.y_knots, &t.packed_idx] {
            assert!(
                array.offset + array.length <= payload_bytes,
                "{}: an array that reaches past the payload",
                t.name
            );
        }
        let curve = &set.curves[t.curve];
        assert_eq!(curve.knots(), t.knots, "{}", t.name);
        assert_eq!(curve.num_levels(), 1 << t.bits, "{}", t.name);
        assert_eq!(
            t.published(),
            t.bits == 4 && t.page_size == 512 && t.knots == 8 && t.cols().is_multiple_of(8),
            "{}",
            t.name
        );
        let decoded =
            decode_named(&archive, &t.name, &DecodeOptions::new(OutDtype::Float32)).unwrap();
        assert_eq!(decoded.numel(), t.numel(), "{}", t.name);
        assert_eq!(set.tensor(&t.name), Some(index), "{}", t.name);
    }
}

#[test]
fn a_tensor_without_pages_is_no_page_tensor() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let set = page_tensors(&archive).unwrap();
    let mut empty = 0;
    for entry in &archive.manifest().entries {
        // Standalone spline pages: in the set when they hold anything, out when empty.
        if entry.is_trajectory()
            || entry.codec != "spline_quantile"
            || entry.kind != EntryKind::Tensor
        {
            continue;
        }
        if entry.numel() == 0 {
            assert_eq!(set.tensor(&entry.name), None, "{}", entry.name);
            empty += 1;
        } else {
            assert!(set.tensor(&entry.name).is_some(), "{}", entry.name);
        }
    }
    assert!(empty > 0, "the golden archive holds a tensor without pages");
}

/// The record archive's tensors, as the tool's `record.json` says they were encoded: the
/// records where their meta keeps them, the float16 knots where the tensor fell back.
#[test]
fn the_record_archive_lists_records_and_fallbacks() {
    let archive = Archive::open(golden("record.waeq")).unwrap();
    let set = page_tensors(&archive).unwrap();
    let payload_bytes = archive.manifest().payload_bytes;
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(golden("record.json")).expect("record.json"))
            .expect("record.json parses");
    let mut listed = 0;
    for want in expected["tensors"].as_array().unwrap() {
        let name = want["name"].as_str().unwrap();
        let index = set
            .tensor(name)
            .unwrap_or_else(|| panic!("{name} is not listed"));
        listed += 1;
        let tensor = &set.tensors[index];
        let shape: Vec<u64> = want["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap())
            .collect();
        assert_eq!(tensor.shape, shape, "{name}");
        assert_eq!(tensor.bits as u64, want["bits"].as_u64().unwrap(), "{name}");
        assert_eq!(
            tensor.page_size as u64,
            want["page_size"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            tensor.num_pages as u64,
            want["num_pages"].as_u64().unwrap(),
            "{name}"
        );
        let width = want["curve_record"].as_u64().unwrap();
        match width {
            0 => {
                // The fallbacks keep their float16 knots, and no record in their place.
                assert!(set.record(index).is_none(), "{name}");
                assert_eq!(
                    tensor.y_knots.shape,
                    [tensor.num_pages as u64, tensor.knots as u64],
                    "{name}"
                );
            }
            width => {
                let record = set.record(index).unwrap_or_else(|| panic!("{name}"));
                assert_eq!(u64::from(record.width), width, "{name}");
                // The tensor itself holds no knot values: the record says what they are.
                assert_eq!(tensor.y_knots.length, 0, "{name}");
                let curves = if width == 35 { 1024 } else { 64 };
                // 25 bits of maximum, end and tail, six residuals and the curve index:
                // 64 curves give the index 6 bits, so an inner knot's code is (w - 31) / 6.
                let inner_bits = if width == 35 { 0 } else { (width - 31) / 6 };
                assert_eq!(u64::from(record.curves), curves, "{name}");
                assert_eq!(u64::from(record.inner_bits), inner_bits, "{name}");
                assert_eq!(record.knot_records.dtype, "uint8", "{name}");
                assert_eq!(
                    record.knot_records.shape,
                    [woeq::record::stream_bytes(tensor.num_pages, record.width) as u64],
                    "{name}"
                );
                assert_eq!(record.curve_templates.dtype, "int16", "{name}");
                assert_eq!(record.curve_templates.shape, [curves, 6], "{name}");
                assert_eq!(record.curve_steps.dtype, "uint8", "{name}");
                assert_eq!(record.curve_steps.shape, [6], "{name}");
                for array in [
                    &record.knot_records,
                    &record.curve_templates,
                    &record.curve_steps,
                    &tensor.packed_idx,
                ] {
                    assert!(
                        array.offset + array.length <= payload_bytes,
                        "{name}: an array that reaches past the payload"
                    );
                }
                assert_eq!(tensor.packed_idx.dtype, "uint8", "{name}");
                assert_eq!(
                    set.bytes(index),
                    bits::packed_len(tensor.num_pages * tensor.page_size, tensor.bits) as u64
                        + record.bytes(),
                    "{name}"
                );
                assert_eq!(
                    want["kernel"].as_str().unwrap(),
                    if tensor.tiled() {
                        "tiled"
                    } else if tensor.published() {
                        "published"
                    } else {
                        "generic"
                    },
                    "{name}"
                );
            }
        }
    }
    assert_eq!(
        listed,
        set.tensors.len(),
        "every page tensor of the archive is in record.json"
    );
    // Both ends of the tails occur among a tensor's records, and the pages whose maximum
    // is 0 keep records of zeros, which expand to eight knots of 0x0000.
    let index = set.tensor("rec67_pub.weight").unwrap();
    let record = set.record(index).unwrap();
    let tensor = &set.tensors[index];
    let mut stream = vec![0u8; record.knot_records.length as usize];
    archive
        .read_slice(&record.knot_records, 0, &mut stream)
        .unwrap();
    let layout = woeq::record::Layout {
        width: record.width,
        curves: record.curves,
        inner_bits: record.inner_bits,
    };
    let mut templates = vec![0u8; record.curve_templates.length as usize];
    archive
        .read_slice(&record.curve_templates, 0, &mut templates)
        .unwrap();
    let templates: Vec<i16> = woeq::tensor::view_ref::<i16>(&templates).to_vec();
    let mut steps = vec![0u8; record.curve_steps.length as usize];
    archive
        .read_slice(&record.curve_steps, 0, &mut steps)
        .unwrap();
    let (mut ends, mut zeros) = ([false, false], 0);
    for page in 0..tensor.num_pages {
        let fields = woeq::record::page_fields(&stream, page, layout);
        ends[usize::from(fields.end)] = true;
        if fields.maximum == 0 {
            let knots = woeq::record::page_knots(&fields, &templates, &steps, layout).unwrap();
            assert_eq!(knots, [0x0000; 8], "page {page}");
            zeros += 1;
        }
    }
    assert!(
        ends[0] && ends[1],
        "a tensor's records hold both ends of the tails"
    );
    assert!(
        zeros > 0,
        "a tensor's records hold a page whose maximum is 0"
    );
}
