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
