"""Write the golden record files the Rust tests hold the GPU kernels to.

    PYTHONPATH=/path/to/waeq/src python3 tools/make_record_golden.py

`record.waeq` is the Python encoder's own archive with page curve records asked for
(`waeq encode --curve-record`): standalone page tensors of every width (67, 73 and 35)
that go to each of the three product kernels, a hybrid trajectory whose basis tensors
carry records of their own and a mixed one beside float16 knots, small awkward tensors
that fall back to float16 knots, and pages whose maximum is 0 (rows zeroed, whose record
is zeros). Everything is seeded, so a run of the tool writes the same bytes.

Beside it:

- `curve_record.json` is waeq's own golden vector file for the record
  (`tests/data/curve_record_golden.json` there: its rational oracle's 211 pages over the
  three widths), which the Rust record module is held to knot for knot.
- `record.json` says what the archive holds: which tensors keep records, which kernel
  each goes to, where a page's record is zeros, and the SHA-256 of every tensor's decode
  as the Python decoder gives it. WoEQ's CPU decoder cannot read records yet, so it does
  not check those hashes; the kernels are held to the record's expansion instead, which
  curve_record.json pins to the oracle.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from waeq.codecs import decode_tensor, decode_trajectory_at, encode_tensor, encode_trajectory
from waeq.container import WaeqReader, WaeqWriter
from waeq.types import CodecConfig

OUT = Path(__file__).resolve().parent.parent / "tests" / "golden"
GOLDEN_VECTORS = "curve_record.json"
ARCHIVE_JSON = "record.json"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def cfg(codec="hybrid", **kwargs) -> CodecConfig:
    base = dict(trajectory_mode="spline", trajectory_ratio=1.0, hybrid_sub_codec="spline_quantile", x_spacing="uniform", extrapolate="linear")
    return CodecConfig(codec=codec, **(base | kwargs))


def source(*shape, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator, dtype=torch.float32) * 0.05).to(torch.bfloat16)


def run_rows(cols: int, page_size: int) -> int | None:
    """The rows a run of the kernel for runs of rows takes, as [PageTensor::run_rows] reads them."""
    if cols % page_size == 0:
        return 1
    if cols % page_size == page_size // 2:
        return 2
    return None


def kernel_of(bits: int, cols: int, rows: int, page_size: int, knots: int) -> str:
    """Which product kernel takes the tensor, as [Kernel::takes] hands them out."""
    published = bits == 4 and page_size == 512 and knots == 8 and cols % 8 == 0
    step = run_rows(cols, page_size)
    tiled = (
        step is not None
        and 3 <= bits <= 6
        and page_size == 512
        and knots == 8
        and cols % 8 == 0
        and step * cols >= page_size
        and rows % step == 0
    )
    if tiled:
        return "tiled"
    if published:
        return "published"
    return "generic"


def zero_records(records: bytes, pages: int, width: int) -> list[int]:
    """The pages whose record is zeros, every bit of it: a zero maximum writes a record of
    zeros. Its bits share bytes with its neighbours' records, so the bytes alone say
    nothing; the bits say everything."""
    zero = []
    for page in range(pages):
        if all(
            not (records[bit >> 3] >> (bit & 7)) & 1
            for bit in range(page * width, (page + 1) * width)
        ):
            zero.append(page)
    return zero


def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.float32:
        return t.numpy().tobytes()
    return t.view(torch.int16).numpy().tobytes()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_archive(path: Path) -> dict:
    """Encode the archive, and say what the Python decoder reads back from it."""
    writer = WaeqWriter(
        codec_config=cfg(bits=4, curve_record=67),
        model_config={"model_type": "golden-record", "hidden_size": 512},
        tokenizer_files={"tokenizer_config.json": "e30="},
    )
    tensors: list[tuple[str, torch.Tensor]] = []

    def standalone(name: str, tensor: torch.Tensor, config: CodecConfig) -> None:
        writer.add_blob(encode_tensor(name, tensor, config), kind="tensor")
        tensors.append((name, tensor))

    def trajectory(name: str, layers: list[torch.Tensor], config: CodecConfig, **kwargs) -> None:
        blob = encode_trajectory(name, layers, config, **kwargs)
        writer.add_blob(blob, kind="trajectory", member_names=tuple(f"{name}.{i}" for i in range(len(layers))))
        tensors.extend((f"{name}.{i}", layer) for i, layer in enumerate(layers))

    # A page tensor of 720 columns keeps a row inside a page: a row of 720 is a page and
    # 208 elements of the next, which the published kernel walks page by page. Rows 3 and
    # 4 are zeros, whose pages 5 and 6 lie whole in them: a page whose maximum is 0, whose
    # record is zeros, through the kernel that reads them.
    rec67_pub = source(256, 720, seed=10)
    rec67_pub[3:5, :] = 0
    standalone("rec67_pub.weight", rec67_pub, cfg("spline_quantile", bits=4, curve_record=67))
    standalone("rec73_pub.weight", source(128, 720, seed=11), cfg("spline_quantile", bits=4, curve_record=73))

    # Rows of whole pages, and of two and a half pages, at every width the kernel for runs
    # of rows takes. The 35-bit record asks a thousand pages of its own: its table of 1024
    # curves is dearer than what the records of a small tensor save.
    standalone("rec67_tile6.weight", source(128, 1536, seed=12), cfg("spline_quantile", bits=6, curve_record=67))
    standalone("rec73_tile3.weight", source(128, 1536, seed=13), cfg("spline_quantile", bits=3, curve_record=73))
    standalone("rec35_tile5.weight", source(384, 1536, seed=14), cfg("spline_quantile", bits=5, curve_record=35))
    standalone("rec67_pair6.weight", source(64, 1280, seed=15), cfg("spline_quantile", bits=6, curve_record=67))
    standalone("rec35_pair6.weight", source(832, 1280, seed=16), cfg("spline_quantile", bits=6, curve_record=35))

    # Widths and shapes the other two kernels do not take: 7 and 8 bits, and pages of 64.
    standalone("rec73_gen7.weight", source(320, 720, seed=17), cfg("spline_quantile", bits=7, curve_record=73))
    standalone("rec35_gen8.weight", source(384, 1536, seed=18), cfg("spline_quantile", bits=8, curve_record=35))
    standalone("rec67_narrow.weight", source(128, 256, seed=19), cfg("spline_quantile", bits=4, curve_record=67, page_size=64))

    # Small and awkward: fewer pages than the record's curves, and a record with its tables
    # dearer than the float16 knots it would replace (104 pages at 73 bits, where 115 make
    # it pay). Both keep their float16 knots, and no curve_record in their meta.
    standalone("rec67_small.weight", source(8, 512, seed=20), cfg("spline_quantile", bits=4, curve_record=67))
    standalone("rec73_fallback.weight", source(104, 512, seed=21), cfg("spline_quantile", bits=4, curve_record=73))

    # A hybrid trajectory whose every basis tensor carries the curves of its own pages, and
    # one beside basis tensors that keep theirs as float16 knots.
    trajectory("rechybrid", [source(256, 512, seed=s) for s in (30, 31)], cfg(bits=4, curve_record=67))
    trajectory(
        "hybridmix",
        [source(256, 512, seed=s) for s in (40, 41, 42)],
        cfg(bits=4),
        sub_configs=[cfg(bits=4, curve_record=67), cfg(bits=4), cfg(bits=6, curve_record=73)],
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = writer.finalize(path, summary_metrics={"golden_record": True})

    expected: dict = {"payload_sha256": manifest.sha256, "tensors": []}
    want_record = {
        "rec67_pub.weight": 67, "rec73_pub.weight": 73,
        "rec67_tile6.weight": 67, "rec73_tile3.weight": 73, "rec35_tile5.weight": 35,
        "rec67_pair6.weight": 67, "rec35_pair6.weight": 35,
        "rec73_gen7.weight": 73, "rec35_gen8.weight": 35, "rec67_narrow.weight": 67,
        "rec67_small.weight": 0, "rec73_fallback.weight": 0,
        "rechybrid.0": 67, "rechybrid.1": 67,
        "hybridmix.0": 67, "hybridmix.1": 0, "hybridmix.2": 73,
    }
    kernels: dict[str, int] = {"generic": 0, "published": 0, "tiled": 0}
    zero_pages: dict[str, list[int]] = {}
    with WaeqReader(path) as reader:
        assert reader.verify_checksum()
        for entry in reader.manifest.entries:
            blob = reader.read_blob(entry)
            names = entry.member_names if entry.kind == "trajectory" else (entry.name,)
            for index, name in enumerate(names):
                metas = (
                    blob.meta.get("sub_metas", [{}] * len(names))[index]
                    if entry.kind == "trajectory"
                    else blob.meta
                )
                width = int(metas.get("curve_record", 0) or 0)
                assert width == want_record[name], (
                    f"{name}: the encoder kept curve_record {width}, where the tensors "
                    f"were shaped for {want_record[name]}"
                )
                bits = int(metas["bits"])
                page_size = int(metas["page_size"])
                num_pages = int(metas["num_pages"])
                # A member of a trajectory is one basis tensor: the layer's shape, which is
                # the entry's shape without the members stacked in front of it.
                shape = list(blob.shape) if entry.kind != "trajectory" else list(blob.shape[1:])
                rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
                cols = int(shape[-1]) if shape else 1
                digests = {}
                x = float(blob.meta["x_coords"][index]) if entry.kind == "trajectory" else None
                for dtype_name, dtype in DTYPES.items():
                    tensor = (
                        decode_trajectory_at(blob, x, dtype=dtype) if x is not None else decode_tensor(blob, dtype=dtype)
                    )
                    digests[dtype_name] = sha(tensor_bytes(tensor))
                if width:
                    prefix = "" if entry.kind != "trajectory" else f"basis_{index}."
                    records = blob.arrays[f"{prefix}knot_records"]
                    zero = zero_records(records, num_pages, width)
                    if zero:
                        zero_pages[name] = zero
                    kernels[kernel_of(bits, cols, rows, page_size, int(metas["num_knots"]))] += 1
                expected["tensors"].append({
                    "name": name,
                    "shape": shape,
                    "bits": bits,
                    "page_size": page_size,
                    "num_pages": num_pages,
                    "curve_record": width,
                    "kernel": kernel_of(bits, cols, rows, page_size, int(metas["num_knots"])) if width else None,
                    "sha256": digests,
                })
    expected["zero_pages"] = zero_pages
    expected["kernels"] = kernels
    # The pages whose maximum is 0 are the point of the zeroed rows: without them, the fit
    # has changed under the tensors.
    assert zero_pages.get("rec67_pub.weight"), "no page of rec67_pub.weight kept a record of zeros"
    for kernel, count in kernels.items():
        assert count > 0, f"no record tensor goes to the {kernel} kernel: the tensors were shaped for one"
    return expected


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # waeq's own golden vectors, kept where the Rust record module reads them. Another
    # checkout of the package takes WAEQ_DIR.
    root = Path(os.environ.get("WAEQ_DIR", "/mnt/Matrix/Work/waeq-wt/pages"))
    source_vectors = root / "tests" / "data" / "curve_record_golden.json"
    text = source_vectors.read_text(encoding="utf-8")
    (OUT / GOLDEN_VECTORS).write_text(text)
    pages = sum(len(case["pages"]) for case in json.loads(text)["cases"])

    expected = record_archive(OUT / "record.waeq")
    (OUT / ARCHIVE_JSON).write_text(json.dumps(expected, indent=1) + "\n")
    records = sum(1 for t in expected["tensors"] if t["curve_record"])
    size = (OUT / "record.waeq").stat().st_size
    print(
        f"wrote curve_record.json ({pages} golden pages), record.waeq ({size:,} bytes, "
        f"{len(expected['tensors'])} tensors, {records} with records), record.json; "
        f"kernels {expected['kernels']}, zero-record pages at {expected['zero_pages']}"
    )


if __name__ == "__main__":
    sys.exit(main())
