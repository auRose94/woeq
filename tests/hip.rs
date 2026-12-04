//! The HIP kernels against the CPU decoder: on the golden archive, and with
//! `WOEQ_HIP_ARCHIVE` naming one, on a larger archive. With the `hip` feature only, and
//! the launches are small: no tensor over the limit, whatever the kernel's speed.

#![cfg(feature = "hip")]

use std::path::{Path, PathBuf};

use woeq::container::Archive;
use woeq::dtype::OutDtype;
use woeq::hip::{CHECK_LIMIT, Check, Device, MAX_LEVELS, Matmul, check, pattern};
use woeq::pages::{PageSet, PageTensor, page_tensors};
use woeq::runner::ordered;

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

/// The golden archive's tensors within the kernels' tables, on a `Matmul`, given to `with`
/// with their indices.
fn on_golden(with: impl FnOnce(&mut Matmul, &[u32])) {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let mut set = page_tensors(&archive).unwrap();
    set.tensors
        .retain(|t| set.curves[t.curve].num_levels() <= MAX_LEVELS);
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    let indices: Vec<u32> = (0..set.tensors.len() as u32).collect();
    with(&mut matmul, &indices);
}

/// Every tensor's input set to the check's pattern.
fn set_inputs(matmul: &mut Matmul, indices: &[u32]) {
    for &i in indices {
        let cols = matmul.tensors()[i as usize].cols() as usize;
        matmul.set_input(i as usize, &pattern(cols));
    }
}

/// The outputs of `indices`, each as it stands.
fn outputs(matmul: &Matmul, indices: &[u32]) -> Vec<Vec<f32>> {
    indices
        .iter()
        .map(|&i| matmul.output(i as usize).to_vec())
        .collect()
}

fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.iter().map(Vec::len).eq(b.iter().map(Vec::len))
        && a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn launches_left_to_the_device_give_what_waiting_for_each_does() {
    on_golden(|matmul, indices| {
        set_inputs(matmul, indices);
        matmul.multiply(indices, OutDtype::BFloat16).unwrap();
        let waited = outputs(matmul, indices);
        // A few tensors at a time, none of them waited for until the end.
        for chunk in indices.chunks(3) {
            matmul.launch(chunk, OutDtype::BFloat16).unwrap();
        }
        matmul.wait().unwrap();
        assert!(same_bits(&waited, &outputs(matmul, indices)));
        // The same, a tensor at a time, with a launch of nothing after each.
        for &i in indices {
            matmul.launch(&[i], OutDtype::BFloat16).unwrap();
            matmul.launch_nothing().unwrap();
        }
        matmul.wait().unwrap();
        assert!(same_bits(&waited, &outputs(matmul, indices)));
    });
}

#[test]
fn a_full_ring_waits_before_a_slot_is_refilled() {
    on_golden(|matmul, indices| {
        let dtype = OutDtype::BFloat16;
        let depth = matmul.queue_depth();
        // Each tensor's product of the check's pattern.
        set_inputs(matmul, indices);
        let reference: Vec<Vec<f32>> = indices
            .iter()
            .map(|&i| {
                matmul.multiply(&[i], dtype).unwrap();
                matmul.output(i as usize).to_vec()
            })
            .collect();
        // Then every output made something else, so that a launch the device never ran as
        // it was placed cannot pass for one that wrote.
        for &i in indices {
            let cols = matmul.tensors()[i as usize].cols() as usize;
            matmul.set_input(
                i as usize,
                &pattern(cols).iter().map(|v| -v).collect::<Vec<_>>(),
            );
        }
        matmul.multiply(indices, dtype).unwrap();
        set_inputs(matmul, indices);

        // The ring filled with a different tensor in each launch, 32 jobs of it so that the
        // device falls behind the host, then more launches of one tensor left out of them:
        // they refill the slots of launches the device may not have come to.
        let others: Vec<u32> = indices.iter().copied().skip(1).collect();
        let started = std::time::Instant::now();
        for k in 0..depth {
            let long = vec![others[k % others.len()]; 32];
            matmul.launch(&long, dtype).unwrap();
        }
        for _ in 0..24 {
            matmul.launch(&[indices[0]; 32], dtype).unwrap();
        }
        let queued = started.elapsed();
        matmul.wait().unwrap();
        eprintln!(
            "the ring filled in {queued:?}; the wait after it took {:?}",
            started.elapsed() - queued
        );
        for (&i, want) in indices.iter().zip(&reference) {
            let got = matmul.output(i as usize).to_vec();
            assert!(
                same_bits(std::slice::from_ref(want), std::slice::from_ref(&got)),
                "{} differs after launches the ring gave it no time for",
                matmul.tensors()[i as usize].name
            );
        }
    });
}

#[test]
fn a_pass_launches_one_kernel_a_kind() {
    on_golden(|matmul, indices| {
        // What gives a tensor its kernel: the generic one, the published one, or the one
        // for runs of rows, which is compiled for a width of page and a length of run.
        let kinds: std::collections::BTreeSet<(u8, u32, Option<u64>)> = matmul
            .tensors()
            .iter()
            .map(|t| {
                if t.tiled() {
                    (2, t.bits, t.run_rows())
                } else if t.published() {
                    (1, 0, None)
                } else {
                    (0, 0, None)
                }
            })
            .collect();
        assert_eq!(matmul.launches(indices), kinds.len());
        assert_eq!(matmul.launches(&[]), 0);
    });
}

#[test]
fn a_row_range_decodes_as_its_slice_of_the_whole() {
    on_golden(|matmul, indices| {
        let dtype = OutDtype::BFloat16;
        // A tensor of at least three rows, each a whole page.
        let found = indices.iter().copied().find(|&i| {
            let t = &matmul.tensors()[i as usize];
            t.cols() % t.page_size as u64 == 0 && t.rows() >= 3
        });
        let Some(i) = found else {
            eprintln!("the golden archive has no tensor of three rows of whole pages: none read");
            return;
        };
        let (cols, rows) = (
            matmul.tensors()[i as usize].cols() as usize,
            matmul.tensors()[i as usize].rows(),
        );
        let whole = matmul.decode(i as usize, dtype).unwrap();
        let part = matmul.rows(i as usize, 1, 2, dtype).unwrap();
        assert!(same_bits(
            std::slice::from_ref(&whole[cols..3 * cols].to_vec()),
            std::slice::from_ref(&part)
        ));
        assert!(matmul.rows(i as usize, rows - 1, 2, dtype).is_err());
        assert!(matmul.rows(i as usize, 0, 0, dtype).is_err());
    });
}

#[test]
fn the_outputs_lie_where_their_places_say() {
    on_golden(|matmul, indices| {
        set_inputs(matmul, indices);
        matmul.multiply(indices, OutDtype::BFloat16).unwrap();
        for &i in indices {
            let rows = matmul.tensors()[i as usize].rows() as usize;
            let at = matmul.output_offset(i as usize);
            assert_eq!(matmul.outputs(at, rows), matmul.output(i as usize));
        }
    });
}

#[test]
fn an_ordered_set_keeps_a_layer_together() {
    let tensor = |name: &str| PageTensor {
        name: name.into(),
        shape: vec![512, 512],
        bits: 4,
        page_size: 512,
        num_pages: 512,
        knots: 8,
        curve: 0,
        y_knots: woeq::container::ArrayInfo {
            offset: 0,
            length: 0,
            shape: Vec::new(),
            dtype: "uint8".into(),
        },
        packed_idx: woeq::container::ArrayInfo {
            offset: 0,
            length: 0,
            shape: Vec::new(),
            dtype: "uint8".into(),
        },
    };
    let names = [
        "model.layers.1.self_attn.v_proj.weight",
        "lm_head.weight",
        "model.layers.10.mlp.up_proj.weight",
        "model.layers.2.self_attn.q_proj.weight",
        "model.layers.1.mlp.gate_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
    ];
    let set = PageSet {
        tensors: names.iter().map(|n| tensor(n)).collect(),
        ..PageSet::default()
    };
    let ordered: Vec<String> = ordered(set).tensors.into_iter().map(|t| t.name).collect();
    // What belongs to no layer first; then a layer at a time by number, its attention
    // before its feed-forward block, and the archive's order within each.
    assert_eq!(
        ordered,
        [
            "lm_head.weight",
            "model.layers.1.self_attn.v_proj.weight",
            "model.layers.1.self_attn.k_proj.weight",
            "model.layers.1.mlp.gate_proj.weight",
            "model.layers.2.self_attn.q_proj.weight",
            "model.layers.10.mlp.up_proj.weight",
        ]
    );
}
