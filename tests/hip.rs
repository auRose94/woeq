//! The HIP kernels against the CPU decoder: on the golden archive, and with
//! `WOEQ_HIP_ARCHIVE` naming one, on a larger archive. With the `hip` feature only, and
//! the launches are small: no tensor over the limit, whatever the kernel's speed.

#![cfg(feature = "hip")]

use std::path::{Path, PathBuf};

use woeq::container::Archive;
use woeq::dtype::OutDtype;
use woeq::hip::{CHECK_LIMIT, Check, Device, MAX_LEVELS, Matmul, check};
use woeq::pages::page_tensors;

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join(name)
}

fn check_archive(path: &Path, sample: usize, limit: u64, within_tables: bool) -> Check {
    let archive = Archive::open(path).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let mut set = page_tensors(&archive).unwrap();
    if within_tables {
        // The golden archive tries every width; the kernels' tables take the pages of 6 bits.
        set.tensors
            .retain(|t| set.curves[t.curve].num_levels() <= MAX_LEVELS);
    }
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    check(&archive, &mut matmul, sample, limit).unwrap()
}

#[test]
fn the_kernels_match_the_decoder_on_the_golden_archive() {
    let report = check_archive(&golden("small.waeq"), usize::MAX, CHECK_LIMIT, true);
    eprintln!("the golden archive: {report}");
    assert!(report.tensors > 0);
    assert!(report.is_clean(), "{report}");
}

#[test]
fn the_kernels_match_the_decoder_on_a_named_archive() {
    let Ok(path) = std::env::var("WOEQ_HIP_ARCHIVE") else {
        eprintln!("WOEQ_HIP_ARCHIVE names no archive: none checked");
        return;
    };
    let report = check_archive(Path::new(&path), 24, 1 << 20, false);
    eprintln!("{path}: {report}");
    assert!(report.tensors > 0);
    assert!(report.is_clean(), "{report}");
}

#[test]
fn a_float64_is_refused_before_any_launch() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let mut set = page_tensors(&archive).unwrap();
    set.tensors
        .retain(|t| set.curves[t.curve].num_levels() <= MAX_LEVELS);
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    let index = set.tensors.len() as u32 - 1;
    let error = matmul.multiply(&[index], OutDtype::Float64).unwrap_err();
    assert!(matches!(error, woeq::Error::Unsupported(_)), "{error}");
    let error = matmul
        .decode(index as usize, OutDtype::Float64)
        .unwrap_err();
    assert!(matches!(error, woeq::Error::Unsupported(_)), "{error}");
}

#[test]
fn pages_beyond_the_tables_are_refused() {
    // The golden archive holds pages of 8 bits, 256 levels where the tables take 64.
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = page_tensors(&archive).unwrap();
    let error = Matmul::new(&mapped, &set, archive.payload_start()).unwrap_err();
    assert!(matches!(error, woeq::Error::Unsupported(_)), "{error}");
    eprintln!("refused: {error}");
}
