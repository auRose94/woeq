//! The HIP kernels against the CPU decoder: on the golden archive, and with
//! `WOEQ_HIP_ARCHIVE` naming one, on a larger archive. With the `hip` feature only, and
//! the launches are small: no tensor over the limit, whatever the kernel's speed.

#![cfg(feature = "hip")]

use std::path::{Path, PathBuf};

use woeq::container::Archive;
use woeq::dtype::OutDtype;
use woeq::hip::{CHECK_LIMIT, COLUMNS, Check, Device, MAX_LEVELS, Matmul, check, pattern};
use woeq::pages::{PageSet, PageTensor, page_tensors};
use woeq::runner::{Qwen2, ordered};
use woeq::spline::PageCurve;

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join(name)
}

fn check_archive(path: &Path, sample: usize, limit: u64) -> Check {
    let archive = Archive::open(path).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = page_tensors(&archive).unwrap();
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    check(&archive, &mut matmul, sample, limit).unwrap()
}

#[test]
fn the_kernels_match_the_decoder_on_the_golden_archive() {
    let report = check_archive(&golden("small.waeq"), usize::MAX, CHECK_LIMIT);
    eprintln!("the golden archive: {report}");
    assert!(report.tensors > 0);
    assert!(report.is_clean(), "{report}");
}

/// The record archive's tensors, on a `Matmul`, given to `with` with the set and its
/// indices.
fn on_record(with: impl FnOnce(&PageSet, &mut Matmul, &[u32])) {
    let archive = Archive::open(golden("record.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = page_tensors(&archive).unwrap();
    assert!(
        !set.records.is_empty(),
        "the record archive lists no records"
    );
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    let indices: Vec<u32> = (0..set.tensors.len() as u32).collect();
    with(&set, &mut matmul, &indices);
}

/// What `record.json` says the tool encoded: the tensors, their widths and their kernels.
fn record_json() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(golden("record.json")).expect("record.json"))
        .expect("record.json parses")
}

#[test]
fn the_kernels_match_the_record_expansion_on_the_record_archive() {
    let archive = Archive::open(golden("record.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = page_tensors(&archive).unwrap();
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    // Every tensor of the archive, however it keeps its curves: the record tensors go
    // against the record's own expansion (the CPU decoder cannot read them yet), the
    // fallbacks against the decoder.
    let report = check(&archive, &mut matmul, usize::MAX, CHECK_LIMIT).unwrap();
    eprintln!("the record archive: {report}");
    let want = record_json();
    assert_eq!(
        report.tensors,
        want["tensors"].as_array().unwrap().len(),
        "every tensor of the archive takes part"
    );
    assert!(report.is_clean(), "{report}");
    // Every kernel the archive was shaped for took a record tensor: the generic one on
    // the widths and shapes the others do not take, the published one on the 4-bit pages
    // that do not fill their runs, and the one for runs of rows on the rest.
    let mut kernels = std::collections::BTreeMap::new();
    for (i, want) in want["tensors"].as_array().unwrap().iter().enumerate() {
        if want["curve_record"].as_u64().unwrap() != 0 {
            let name = &set.tensors[i];
            let kernel = if name.tiled() {
                "tiled"
            } else if name.published() {
                "published"
            } else {
                "generic"
            };
            assert_eq!(
                want["kernel"].as_str().unwrap(),
                kernel,
                "{} takes the kernel the tool says",
                name.name
            );
            *kernels.entry(kernel).or_insert(0) += 1;
        }
    }
    assert_eq!(
        kernels.len(),
        3,
        "record tensors go to all three kernels: {kernels:?}"
    );
}

#[test]
fn the_kernels_match_the_decoder_on_a_named_archive() {
    let Ok(path) = std::env::var("WOEQ_HIP_ARCHIVE") else {
        eprintln!("WOEQ_HIP_ARCHIVE names no archive: none checked");
        return;
    };
    let report = check_archive(Path::new(&path), 24, 1 << 20);
    eprintln!("{path}: {report}");
    assert!(report.tensors > 0);
    assert!(report.is_clean(), "{report}");
}

#[test]
fn a_float64_is_refused_before_any_launch() {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = page_tensors(&archive).unwrap();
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
    // A curve with a level more than the tables take, on a tensor of the golden archive's
    // shape: refused as the set is placed, before anything reaches the device.
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let empty = || woeq::container::ArrayInfo {
        offset: 0,
        length: 0,
        shape: Vec::new(),
        dtype: "uint8".into(),
    };
    let set = PageSet {
        tensors: vec![PageTensor {
            name: "beyond.weight".into(),
            shape: vec![512, 512],
            bits: 9,
            page_size: 512,
            num_pages: 512,
            knots: 8,
            curve: 0,
            y_knots: empty(),
            packed_idx: empty(),
        }],
        curves: vec![PageCurve::new(&[-1.0, 0.0, 1.0], MAX_LEVELS + 1).unwrap()],
        ..PageSet::default()
    };
    let error = Matmul::new(&mapped, &set, archive.payload_start()).unwrap_err();
    assert!(matches!(error, woeq::Error::Unsupported(_)), "{error}");
    assert!(format!("{error}").contains("beyond.weight"), "{error}");
    eprintln!("refused: {error}");
}

/// The golden archive's tensors, on a `Matmul`, given to `with` with their indices.
fn on_golden(with: impl FnOnce(&mut Matmul, &[u32])) {
    let archive = Archive::open(golden("small.waeq")).unwrap();
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = page_tensors(&archive).unwrap();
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

/// `batch` inputs for each tensor of `indices`: each input of a tensor from its own seed, so
/// that no two of a batch are one input.
fn batch_inputs(matmul: &Matmul, indices: &[u32], batch: usize) -> Vec<Vec<Vec<f32>>> {
    indices
        .iter()
        .enumerate()
        .map(|(t, &i)| {
            let cols = matmul.tensors()[i as usize].cols() as usize;
            (0..batch)
                .map(|c| {
                    let mut state = 0x9E37_79B9_7F4A_7C15u64
                        ^ ((t as u64 * 7919 + c as u64).wrapping_mul(0x9E37_79B9));
                    (0..cols)
                        .map(|_| {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            ((state >> 40) as f32 / 16_777_216.0 - 1.0) * 2.0
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn a_batch_gives_every_input_the_bits_of_its_product_alone() {
    on_golden(|matmul, indices| {
        // A tile of the kernels for a batch is COLUMNS inputs: whole tiles, a short one, both.
        // A block takes one tile or, aimed at a block, all of a batch's.
        for (aim, batch) in [
            (0usize, 1usize),
            (0, 7),
            (0, COLUMNS),
            (0, COLUMNS + 1),
            (1, 9),
            (1, 17),
        ] {
            if aim > 0 {
                matmul.set_batch_aim(aim);
            }
            for dtype in [OutDtype::Float32, OutDtype::BFloat16] {
                let inputs = batch_inputs(matmul, indices, batch);
                // Alone: an input at a time, every tensor of the set in its launches.
                let mut alone = Vec::new();
                for (c, _) in inputs[0].iter().enumerate() {
                    for (t, &i) in indices.iter().enumerate() {
                        matmul.set_input(i as usize, &inputs[t][c]);
                    }
                    matmul.multiply(indices, dtype).unwrap();
                    alone.push(
                        indices
                            .iter()
                            .map(|&i| matmul.output(i as usize).to_vec())
                            .collect::<Vec<_>>(),
                    );
                }
                // The batch: every input at once, from what no product gives.
                for (t, &i) in indices.iter().enumerate() {
                    matmul.set_inputs(i as usize, &inputs[t].concat());
                }
                assert_eq!(matmul.batch(), batch);
                matmul.poison_batch_outputs().unwrap();
                matmul.multiply_batch(indices, dtype).unwrap();
                let places = matmul.batch_places(indices);
                for (c, want) in alone.iter().enumerate() {
                    let got: Vec<Vec<f32>> = indices
                        .iter()
                        .enumerate()
                        .map(|(t, &i)| {
                            let rows = matmul.tensors()[i as usize].rows() as usize;
                            matmul.batch_outputs(c, places[t], rows).to_vec()
                        })
                        .collect();
                    if !same_bits(want, &got) {
                        let differ: Vec<&str> = indices
                            .iter()
                            .enumerate()
                            .filter(|(t, _)| want[*t] != got[*t])
                            .map(|(_, &i)| matmul.tensors()[i as usize].name.as_str())
                            .collect();
                        panic!(
                            "a batch of {batch} as {dtype:?}, aimed at {aim} block, input {c}, differs on {differ:?}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn the_outputs_of_a_batch_lie_where_their_places_say() {
    on_golden(|matmul, indices| {
        let batch = 3;
        for (t, &i) in indices.iter().enumerate() {
            matmul.set_inputs(
                i as usize,
                &batch_inputs(matmul, indices, batch)[t].concat(),
            );
        }
        matmul.multiply_batch(indices, OutDtype::Float32).unwrap();
        // Each tensor after the rows of the tensors before it, and every input alike.
        let mut place = 0;
        let places = matmul.batch_places(indices);
        for (t, &i) in indices.iter().enumerate() {
            let rows = matmul.tensors()[i as usize].rows() as usize;
            assert_eq!(places[t], place);
            for at in 0..batch {
                let whole = matmul.batch_outputs(at, 0, place + rows);
                assert_eq!(&whole[place..], matmul.batch_outputs(at, place, rows));
            }
            place += rows;
        }
    });
}

/// A batch on the record archive, every input's product the bits of its own: the kernels
/// for a batch read the knots' records as their one-input kernels do. Whole tiles and
/// short ones, a block a tile and a block for them all.
#[test]
fn a_batch_on_the_record_archive_gives_every_input_the_bits_of_its_product_alone() {
    on_record(|_set, matmul, indices| {
        for (aim, batch) in [(0usize, 1usize), (0, 7), (1, 9), (0, 17)] {
            if aim > 0 {
                matmul.set_batch_aim(aim);
            }
            for dtype in [OutDtype::Float32, OutDtype::BFloat16] {
                let inputs = batch_inputs(matmul, indices, batch);
                let mut alone = Vec::new();
                for (c, _) in inputs[0].iter().enumerate() {
                    for (t, &i) in indices.iter().enumerate() {
                        matmul.set_input(i as usize, &inputs[t][c]);
                    }
                    matmul.multiply(indices, dtype).unwrap();
                    alone.push(
                        indices
                            .iter()
                            .map(|&i| matmul.output(i as usize).to_vec())
                            .collect::<Vec<_>>(),
                    );
                }
                for (t, &i) in indices.iter().enumerate() {
                    matmul.set_inputs(i as usize, &inputs[t].concat());
                }
                matmul.poison_batch_outputs().unwrap();
                matmul.multiply_batch(indices, dtype).unwrap();
                let places = matmul.batch_places(indices);
                for (c, want) in alone.iter().enumerate() {
                    let got: Vec<Vec<f32>> = indices
                        .iter()
                        .enumerate()
                        .map(|(t, &i)| {
                            let rows = matmul.tensors()[i as usize].rows() as usize;
                            matmul.batch_outputs(c, places[t], rows).to_vec()
                        })
                        .collect();
                    assert!(
                        same_bits(want, &got),
                        "a batch of {batch} as {dtype:?}, aimed at {aim} block, input {c} differs"
                    );
                }
            }
        }
    });
}

/// Rows read apart from a record tensor, whose records are a bit a page and no byte a
/// page: what the job's stream skips stays a count of bits.
#[test]
fn a_row_range_of_a_record_tensor_decodes_as_its_slice() {
    on_record(|set, matmul, indices| {
        let dtype = OutDtype::BFloat16;
        let found = indices.iter().copied().find(|&i| {
            let t = &matmul.tensors()[i as usize];
            set.record(i as usize).is_some() && t.cols() % t.page_size as u64 == 0 && t.rows() >= 3
        });
        let Some(i) = found else {
            eprintln!("the record archive has no record tensor of whole-page rows: none read");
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
    });
}

#[test]
fn a_batch_launch_refuses_a_tensor_whose_inputs_do_not_hold() {
    on_golden(|matmul, indices| {
        let (a, b) = (indices[0], indices[1]);
        let [cols_a, cols_b] = [a, b].map(|i| matmul.tensors()[i as usize].cols() as usize);
        matmul.set_inputs(a as usize, &vec![0.0; 3 * cols_a]);
        assert_eq!(matmul.batch(), 3);
        let error = matmul.launch_batch(&[a, b], OutDtype::Float32).unwrap_err();
        let name = &matmul.tensors()[b as usize].name;
        assert!(error.to_string().contains(name.as_str()), "{error}");
        // Set for another batch, the first tensor's inputs are left behind.
        matmul.set_inputs(b as usize, &vec![0.0; 5 * cols_b]);
        assert_eq!(matmul.batch(), 5);
        let error = matmul.launch_batch(&[a, b], OutDtype::Float32).unwrap_err();
        let name = &matmul.tensors()[a as usize].name;
        assert!(error.to_string().contains(name.as_str()), "{error}");
        matmul.multiply_batch(&[b], OutDtype::Float32).unwrap();
    });
}

#[test]
#[should_panic(expected = "not a whole number")]
fn inputs_that_do_not_number_whole_ones_are_refused() {
    on_golden(|matmul, indices| {
        let cols = matmul.tensors()[0].cols() as usize;
        matmul.set_inputs(indices[0] as usize, &vec![0.0; cols + 1]);
    });
}

/// A prompt read several tokens at a time gives what a token at a time gives, on the model
/// that `WOEQ_HIP_RUNNER_ARCHIVE` and `WOEQ_HIP_RUNNER_TOKENS` name, when they name one: the
/// first twelve tokens, in chunks of two, of five and of all twelve.
#[test]
fn a_prompt_read_at_once_is_what_a_token_at_a_time_gives() {
    let (Ok(archive_path), Ok(tokens_path)) = (
        std::env::var("WOEQ_HIP_RUNNER_ARCHIVE"),
        std::env::var("WOEQ_HIP_RUNNER_TOKENS"),
    ) else {
        eprintln!("WOEQ_HIP_RUNNER_ARCHIVE and WOEQ_HIP_RUNNER_TOKENS name no model: none run");
        return;
    };
    let ids: Vec<u32> = std::fs::read_to_string(&tokens_path)
        .expect("read the tokens")
        .split_whitespace()
        .map(|t| t.parse().expect("a token id"))
        .take(12)
        .collect();
    let archive = Archive::open(&archive_path).expect("open the archive");
    let device = Device::new().expect("a HIP device");
    let mapped = device.map(archive.path()).unwrap();
    let set = ordered(page_tensors(&archive).unwrap());
    let mut matmul = Matmul::new(&mapped, &set, archive.payload_start()).unwrap();
    let mut run = |chunk: usize| -> Vec<f32> {
        let mut model = Qwen2::new(&archive, &set, ids.len()).expect("the model");
        if chunk == 1 {
            let mut logits = Vec::new();
            for &token in &ids {
                logits.extend_from_slice(&model.forward(&mut matmul, token).expect("the token"));
            }
            logits
        } else {
            model.read(&mut matmul, &ids, chunk).expect("the prompt")
        }
    };
    let alone = run(1);
    for chunk in [2, 5, ids.len()] {
        let read = run(chunk);
        assert_eq!(alone.len(), read.len());
        // A not-a-number differs from itself in a comparison and not in its bits, and no
        // logits here are one: the bits are what is asked.
        let first = alone
            .iter()
            .zip(&read)
            .position(|(x, y)| x.to_bits() != y.to_bits());
        assert!(
            first.is_none(),
            "a chunk of {chunk}: the logits differ, first at value {first:?} of {}",
            alone.len()
        );
    }
}
