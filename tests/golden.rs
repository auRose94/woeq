//! The decoder against files the Python package wrote (see `tools/make_golden.py`).
//!
//! Every value here was produced by the torch ops of the Python decoder, so each test
//! compares bits. The one exception is a spline trajectory evaluated between its
//! knots: Python takes those weights from a float32 LAPACK solve, this crate from a
//! float64 one, so they are compared within a tolerance there and exactly on knots.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use woeq::bits;
use woeq::container::{Archive, Entry, EntryKind};
use woeq::convert::{F16, f32_to_bf16_bits};
use woeq::decode::{DecodeOptions, decode_member, decode_named, decode_named_into};
use woeq::dtype::OutDtype;
use woeq::quantile::LevelCurve;
use woeq::spline::{PageCurve, level_coords};
use woeq::trajectory::{Extrapolate, spline_basis_row};

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join(name)
}

fn unit(section: &str) -> Value {
    let text = std::fs::read_to_string(golden("unit.json"))
        .expect("tests/golden/unit.json; run tools/make_golden.py");
    serde_json::from_str::<BTreeMap<String, Value>>(&text)
        .expect("unit.json parses")
        .remove(section)
        .expect("section exists")
}

fn u32s(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("a list")
        .iter()
        .map(|v| v.as_u64().expect("an integer") as u32)
        .collect()
}

fn f32s(value: &Value) -> Vec<f32> {
    u32s(value).into_iter().map(f32::from_bits).collect()
}

fn f16s(value: &Value) -> Vec<F16> {
    u32s(value).into_iter().map(|b| F16(b as u16)).collect()
}

fn hex_bytes(value: &str) -> Vec<u8> {
    assert!(value.len().is_multiple_of(2));
    (0..value.len() / 2)
        .map(|i| u8::from_str_radix(&value[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

fn first_mismatch<T: PartialEq + std::fmt::Debug>(ours: &[T], theirs: &[T]) -> Option<String> {
    assert_eq!(ours.len(), theirs.len(), "lengths differ");
    ours.iter().zip(theirs).position(|(a, b)| a != b).map(|i| {
        format!(
            "element {i} of {}: ours {:?}, torch {:?}",
            ours.len(),
            ours[i],
            theirs[i]
        )
    })
}

#[test]
fn level_coordinates_match_torch_linspace() {
    for (n, expected) in unit("linspace").as_object().unwrap() {
        let ours = level_coords(n.parse().unwrap());
        let theirs = f32s(expected);
        let bits: Vec<u32> = ours.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits,
            u32s(expected),
            "n = {n}: {:?}",
            first_mismatch(&ours, &theirs)
        );
    }
}

#[test]
fn float_casts_match_torch() {
    let cast = unit("cast");
    let values = f32s(&cast["f32_bits"]);
    let bf16: Vec<u16> = values.iter().map(|v| f32_to_bf16_bits(*v)).collect();
    let f16: Vec<u16> = values.iter().map(|v| F16::from_f32(*v).0).collect();
    let expected_bf16: Vec<u16> = u32s(&cast["bf16"]).into_iter().map(|b| b as u16).collect();
    let expected_f16: Vec<u16> = u32s(&cast["f16"]).into_iter().map(|b| b as u16).collect();
    assert!(
        first_mismatch(&bf16, &expected_bf16).is_none(),
        "bfloat16: {}",
        first_mismatch(&bf16, &expected_bf16).unwrap_or_default()
    );
    assert!(
        first_mismatch(&f16, &expected_f16).is_none(),
        "float16: {}",
        first_mismatch(&f16, &expected_f16).unwrap_or_default()
    );
}

#[test]
fn bit_unpacking_matches_numpy() {
    for case in unit("unpack").as_array().unwrap() {
        let (width, count) = (
            case["bits"].as_u64().unwrap() as u32,
            case["n"].as_u64().unwrap() as usize,
        );
        let (data, expected) = (
            hex_bytes(case["data"].as_str().unwrap()),
            hex_bytes(case["out"].as_str().unwrap()),
        );
        let mut out = vec![0u8; count];
        bits::unpack_into(&data, width, &mut out).unwrap();
        assert!(
            first_mismatch(&out, &expected).is_none(),
            "bits {width}, n {count}: {}",
            first_mismatch(&out, &expected).unwrap_or_default()
        );
        let mut ranged = vec![0u8; count];
        bits::unpack_range(&data, 0, count, width, &mut ranged).unwrap();
        assert_eq!(ranged, out);
    }
}

#[test]
fn pchip_levels_match_torch() {
    for case in unit("pchip").as_array().unwrap() {
        let (width, x_knots) = (
            case["bits"].as_u64().unwrap() as usize,
            f32s(&case["x_knots"]),
        );
        let (y, expected) = (f16s(&case["y_f16"]), f32s(&case["levels"]));
        let curve = PageCurve::new(&x_knots, 1 << width).unwrap();
        let (mut work, mut out) = (vec![0.0; 2 * x_knots.len()], vec![0.0; 1 << width]);
        for (page, theirs) in y.chunks(x_knots.len()).zip(expected.chunks(1 << width)) {
            let row: Vec<f32> = page.iter().map(|f| f.to_f32()).collect();
            curve.level_values(&row, &mut work, &mut out).unwrap();
            assert!(
                first_mismatch(&out, theirs).is_none(),
                "bits {width}, {} knots: {}",
                x_knots.len(),
                first_mismatch(&out, theirs).unwrap_or_default()
            );
        }
    }
}

#[test]
fn chebyshev_levels_match_torch() {
    for case in unit("chebyshev").as_array().unwrap() {
        let (width, coeffs) = (
            case["bits"].as_u64().unwrap() as usize,
            f16s(&case["coeffs_f16"]),
        );
        let expected = f32s(&case["levels"]);
        let per_page = coeffs.len() * (1 << width) / expected.len();
        let curve = LevelCurve::chebyshev(1 << width);
        let mut out = vec![0.0; 1 << width];
        for (page, theirs) in coeffs.chunks(per_page).zip(expected.chunks(1 << width)) {
            let row: Vec<f32> = page.iter().map(|f| f.to_f32()).collect();
            curve.level_values(&row, &mut [], &mut out).unwrap();
            assert!(
                first_mismatch(&out, theirs).is_none(),
                "bits {width}, {} coefficients: {}",
                per_page,
                first_mismatch(&out, theirs).unwrap_or_default()
            );
        }
    }
}

#[test]
fn spline_weights_match_torch_exactly_on_knots_and_closely_between() {
    let mut worst = 0.0f32;
    let (mut exact, mut close) = (0, 0);
    for case in unit("spline_weights").as_array().unwrap() {
        let x_knots: Vec<f64> = case["x_knots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let x = case["x"].as_f64().unwrap();
        let mode = match case["extrapolate"].as_str().unwrap() {
            "clamp" => Extrapolate::Clamp,
            "linear" => Extrapolate::Linear,
            "cubic" => Extrapolate::Cubic,
            other => panic!("{other}"),
        };
        let ours: Vec<f32> = spline_basis_row(&x_knots, x as f32 as f64, mode)
            .into_iter()
            .map(|w| w as f32)
            .collect();
        let theirs = f32s(&case["weights"]);
        let on_knot = x_knots.contains(&(x as f32 as f64));
        if on_knot {
            assert!(
                first_mismatch(&ours, &theirs).is_none(),
                "x = {x}: {}",
                first_mismatch(&ours, &theirs).unwrap_or_default()
            );
            exact += 1;
        } else {
            let error = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            worst = worst.max(error);
            assert!(
                error < 2e-5,
                "x = {x}, {:?}: weights differ by {error}",
                x_knots.len()
            );
            close += 1;
        }
    }
    eprintln!(
        "spline weights: {exact} on knots were exact, {close} between knots within {worst:e}"
    );
    assert!(exact > 0 && close > 0);
}

fn entry_with_meta(meta: Value) -> Entry {
    Entry {
        name: "group".into(),
        kind: EntryKind::Trajectory,
        codec: "hybrid".into(),
        shape: vec![1],
        orig_dtype: "bfloat16".into(),
        meta,
        arrays: Default::default(),
        member_names: vec!["group.0".into()],
    }
}

#[test]
fn chebyshev_weights_match_torch() {
    for case in unit("chebyshev_weights").as_array().unwrap() {
        let mut meta = case["meta"].as_object().unwrap().clone();
        meta.insert("trajectory_mode".into(), Value::String("chebyshev".into()));
        let entry = entry_with_meta(Value::Object(meta));
        let x = case["x"].as_f64().unwrap();
        let ours = woeq::trajectory::basis_weights_at_x(&entry, x, None).unwrap();
        let theirs = f32s(&case["weights"]);
        assert!(
            first_mismatch(&ours, &theirs).is_none(),
            "x = {x}: {}",
            first_mismatch(&ours, &theirs).unwrap_or_default()
        );
    }
}

/// The record archive (`record.waeq`, the Python encoder's own work with page curve
/// records asked for): every tensor — standalone or a hybrid member, records or the
/// float16-knot fallbacks — decodes to the SHA-256 the Python decoder gave, in every
/// dtype, on one worker and several, and `decode_named_into` writes the same bytes into
/// a caller's buffer. `record.json` holds the digests; its zero-record pages of
/// `rec67_pub.weight` come out as 0x0000 knots through them.
#[test]
fn the_record_archive_decodes_bit_for_bit() {
    let archive = Archive::open(golden("record.waeq")).unwrap();
    assert!(
        archive.verify().unwrap(),
        "the record archive's payload hash"
    );
    let expected: Value =
        serde_json::from_str(&std::fs::read_to_string(golden("record.json")).expect("record.json"))
            .expect("record.json parses");
    let mut with_records = 0;
    let mut hybrid_records = 0;
    for want in expected["tensors"].as_array().unwrap() {
        let name = want["name"].as_str().unwrap();
        for (dtype, digest) in want["sha256"].as_object().unwrap() {
            let dtype = OutDtype::parse(dtype).unwrap();
            for workers in [1, 3] {
                let tensor = decode_named(
                    &archive,
                    name,
                    &DecodeOptions::new(dtype).with_workers(workers),
                )
                .unwrap_or_else(|e| panic!("{name} as {}: {e}", dtype.name()));
                assert_eq!(
                    tensor.sha256(),
                    digest.as_str().unwrap(),
                    "{name} as {} on {workers} workers",
                    dtype.name()
                );
            }
        }
        // The bytes land the same through a caller's buffer, on two workers.
        let fresh = decode_named(
            &archive,
            name,
            &DecodeOptions::new(OutDtype::BFloat16).with_workers(1),
        )
        .unwrap();
        let mut buffer = vec![0xa5u8; fresh.data.len() + 16];
        decode_named_into(
            &archive,
            name,
            &DecodeOptions::new(OutDtype::BFloat16).with_workers(2),
            &mut buffer[..fresh.data.len()],
        )
        .unwrap();
        assert_eq!(
            buffer[..fresh.data.len()],
            fresh.data[..],
            "{name} into a caller's buffer"
        );
        if want["curve_record"].as_u64().unwrap() > 0 {
            with_records += 1;
            if archive.lookup(name).unwrap().1.is_some() {
                hybrid_records += 1;
            }
        }
    }
    assert_eq!(
        with_records, 14,
        "the archive's tensors whose curves are records"
    );
    assert_eq!(
        hybrid_records, 4,
        "records among a hybrid trajectory's basis tensors"
    );
}

fn expected_tensors() -> serde_json::Map<String, Value> {
    let text = std::fs::read_to_string(golden("small.json")).expect("tests/golden/small.json");
    serde_json::from_str::<BTreeMap<String, Value>>(&text)
        .expect("small.json parses")
        .remove("tensors")
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
}

#[test]
fn the_small_archive_verifies_and_decodes_bit_for_bit() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    assert!(
        archive.verify().unwrap(),
        "the golden archive's payload hash"
    );
    assert_eq!(
        archive
            .manifest()
            .tokenizer_files
            .get("tokenizer_config.json")
            .unwrap(),
        "e30="
    );
    assert_eq!(
        archive
            .manifest()
            .tied_weights
            .get("lm_head.weight")
            .unwrap(),
        "embed.weight"
    );
    for (name, digests) in expected_tensors() {
        for (dtype, expected) in digests.as_object().unwrap() {
            let dtype = OutDtype::parse(dtype).unwrap();
            for workers in [1, 3] {
                let tensor = decode_named(
                    &archive,
                    &name,
                    &DecodeOptions::new(dtype).with_workers(workers),
                )
                .unwrap_or_else(|e| panic!("{name} as {}: {e}", dtype.name()));
                assert_eq!(
                    tensor.sha256(),
                    expected["sha256"].as_str().unwrap(),
                    "{name} as {} on {workers} workers",
                    dtype.name()
                );
                assert_eq!(
                    tensor.shape,
                    expected["shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|d| d.as_u64().unwrap())
                        .collect::<Vec<_>>(),
                    "{name}: shape"
                );
            }
        }
    }
}

#[test]
fn between_knot_evaluations_match_python() {
    let text = std::fs::read_to_string(golden("small.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str::<Value>(&text).unwrap()["between"]
        .as_array()
        .unwrap()
        .clone();
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let mut worst = 0.0f32;
    for case in &cases {
        let entry = archive.entry(case["entry"].as_str().unwrap()).unwrap();
        let x = case["x"].as_f64().unwrap();
        let tensor = decode_member(
            &archive,
            entry,
            0,
            Some(x),
            &DecodeOptions::new(OutDtype::Float32),
        )
        .unwrap();
        let bytes = std::fs::read(golden(case["file"].as_str().unwrap())).unwrap();
        let theirs = woeq::tensor::view_ref::<f32>(&bytes);
        assert_eq!(tensor.as_f32().len(), theirs.len());
        let on_knot = entry
            .meta
            .get("x_knots")
            .and_then(Value::as_array)
            .is_some_and(|knots| {
                knots
                    .iter()
                    .any(|k| k.as_f64().unwrap() == (x as f32 as f64))
            });
        let error = tensor
            .as_f32()
            .iter()
            .zip(theirs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if on_knot {
            assert_eq!(error, 0.0, "{} at x = {x} sits on a knot", entry.name);
        } else {
            assert!(
                error < 1e-6,
                "{} at x = {x}: values differ by {error}",
                entry.name
            );
            worst = worst.max(error);
        }
    }
    eprintln!(
        "between knots: {} evaluations, largest difference {worst:e}",
        cases.len()
    );
}

#[test]
fn decoding_into_a_callers_buffer_matches_a_fresh_tensor() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    for (name, digests) in expected_tensors() {
        for (dtype, expected) in digests.as_object().unwrap() {
            let dtype = OutDtype::parse(dtype).unwrap();
            let shape = woeq::decode::tensor_shape(&archive, &name).unwrap();
            let numel: u64 = shape.iter().product();
            // Room on either side of the destination, so an offset write is exercised.
            let mut buffer = vec![0xa5u8; numel as usize * dtype.size() + 24];
            let options = DecodeOptions::new(dtype).with_workers(3);
            woeq::decode::decode_named_into(
                &archive,
                &name,
                &options,
                &mut buffer[8..8 + numel as usize * dtype.size()],
            )
            .unwrap();
            let fresh = decode_named(&archive, &name, &options).unwrap();
            assert_eq!(
                buffer[8..8 + fresh.data.len()],
                fresh.data[..],
                "{name} as {}",
                dtype.name()
            );
            assert!(
                buffer[..8].iter().all(|&b| b == 0xa5)
                    && buffer[8 + fresh.data.len()..].iter().all(|&b| b == 0xa5)
            );
            assert_eq!(fresh.sha256(), expected["sha256"].as_str().unwrap());
        }
        // A destination too small for the tensor is refused, unless the tensor is empty.
        let numel: u64 = woeq::decode::tensor_shape(&archive, &name)
            .unwrap()
            .iter()
            .product();
        let too_small = woeq::decode::decode_named_into(
            &archive,
            &name,
            &DecodeOptions::new(OutDtype::Float32),
            &mut [0u8; 3],
        );
        if numel == 0 {
            too_small.unwrap();
        } else {
            assert_eq!(
                too_small.unwrap_err().to_string(),
                format!(
                    "not a readable .waeq archive: the output holds 3 bytes, fewer than the {} for {numel} elements as float32",
                    numel * 4
                )
            );
        }
    }
}

#[test]
fn the_supported_check_matches_what_decodes() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let names: Vec<String> = archive
        .manifest()
        .tensor_names()
        .map(str::to_string)
        .collect();
    assert!(woeq::decode::unsupported(&archive, names).is_empty());
    let listed = woeq::decode::unsupported(&archive, ["w4.weight", "no.such.tensor", "ident4.0"]);
    assert_eq!(listed, ["no.such.tensor"]);
}

#[test]
fn unknown_codecs_and_names_are_reported() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let error = decode_named(
        &archive,
        "no.such.tensor",
        &DecodeOptions::new(OutDtype::Float32),
    )
    .unwrap_err();
    assert!(matches!(error, woeq::Error::NotFound(_)), "{error}");
    let error = Archive::open(golden("small.json")).unwrap_err();
    assert!(error.to_string().contains("magic"), "{error}");
    let error = Archive::open(golden("does-not-exist.waeq")).unwrap_err();
    assert!(matches!(error, woeq::Error::Io(_)), "{error}");
}

/// The encoder's page fit against `fit_spline_quantile_pages`: every knot value and every
/// coordinate of every page, bit for bit (`fit.json`, written by the same tool).
#[test]
fn fitted_pages_match_python() {
    let text = std::fs::read_to_string(golden("fit.json"))
        .expect("tests/golden/fit.json; run tools/make_golden.py");
    let cases: Vec<Value> = serde_json::from_str(&text).expect("fit.json parses");
    let mut scratch = woeq::fit::Scratch::new();
    for case in &cases {
        let (width, knots, iters, page_len) = (
            case["bits"].as_u64().expect("bits") as u32,
            case["knots"].as_u64().expect("knots") as usize,
            case["lloyd_iters"].as_u64().expect("lloyd_iters") as usize,
            case["page_len"].as_u64().expect("page_len") as usize,
        );
        let what = format!("{width} bits, {knots} knots, pages of {page_len}, {iters} iterations");
        let fit = woeq::fit::PageFit::new(width, knots, iters).expect("a fit");
        let pages = f32s(&case["pages"]);
        let ours = fit.fit(&pages, page_len, &mut scratch);
        let x: Vec<u32> = fit.x_knots().iter().map(|v| v.to_bits()).collect();
        assert!(
            first_mismatch(&x, &u32s(&case["x_knots"])).is_none(),
            "knot coordinates, {what}"
        );
        let y: Vec<u32> = ours.y_knots.iter().map(|&b| u32::from(b)).collect();
        assert!(
            first_mismatch(&y, &u32s(&case["y_knots"])).is_none(),
            "knot values, {what}"
        );
        let mut unpacked = vec![0u8; pages.len()];
        bits::unpack_into(&ours.packed, width, &mut unpacked).expect("the coordinates unpack");
        let expected: Vec<u8> = u32s(&case["idx"]).iter().map(|&v| v as u8).collect();
        assert!(
            first_mismatch(&unpacked, &expected).is_none(),
            "coordinates, {what}"
        );
    }
}

/// The encoder against the Python encoder: a tiny checkpoint, encoded by both, is the
/// same archive to the byte (`tests/golden/checkpoint/`, and `checkpoint.waeq`, which the
/// Python package's `encode_safetensors_model` wrote from it).
#[test]
fn an_archive_is_encoded_with_the_python_encoders_bytes() {
    let directory = std::env::temp_dir().join(format!("woeq-encode-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("a scratch directory");
    let output = directory.join("checkpoint.waeq");
    let options = woeq::encode::EncodeOptions {
        bits: 4,
        workers: 2,
        ..Default::default()
    };
    woeq::encode::encode(&golden("checkpoint"), &output, &options, |_, _| {}).expect("the encode");
    let ours = std::fs::read(&output).expect("the archive written here");
    let _ = std::fs::remove_dir_all(&directory);
    let theirs = std::fs::read(golden("checkpoint.waeq")).expect("Python's archive");
    assert_eq!(ours.len(), theirs.len(), "the archives' lengths");
    if let Some(at) = ours.iter().zip(&theirs).position(|(a, b)| a != b) {
        panic!("the archives differ at byte {at}");
    }
}
