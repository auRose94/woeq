"""The Python binding against the golden files the Python package wrote.

    cargo build --release -p woeq-py
    cp target/release/libwoeq_native.so target/python/woeq_native.so
    PYTHONPATH=target/python python -m pytest py

Every tensor of the small golden archive must come out of `decode` (through DLPack)
and of `decode_into` (into torch tensors and numpy buffers) with the bytes Python
recorded, in every dtype, and `decode_into_many` must place many tensors in one buffer.
The record archive comes out with the Python decoder's bytes too, and the module says
that it reads page curve records.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import woeq_native

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "tests" / "golden" / "small.waeq"
RECORD_ARCHIVE = ROOT / "tests" / "golden" / "record.waeq"
DTYPES = {
    "float32": (torch.float32, np.float32),
    "bfloat16": (torch.bfloat16, None),
    "float16": (torch.float16, np.float16),
    "float64": (torch.float64, np.float64),
}


@pytest.fixture(scope="module")
def archive() -> woeq_native.Archive:
    return woeq_native.Archive(str(ARCHIVE))


@pytest.fixture(scope="module")
def expected() -> dict:
    return json.loads((ROOT / "tests" / "golden" / "small.json").read_text())["tensors"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raw(tensor: torch.Tensor) -> bytes:
    return tensor.contiguous().view(torch.int16).numpy().tobytes() if tensor.element_size() == 2 else tensor.numpy().tobytes()


def test_the_archive_verifies_and_lists_its_tensors(archive, expected):
    assert archive.verify() is True
    assert archive.path == str(ARCHIVE)
    assert sorted(archive.tensor_names()) == sorted(expected)
    assert archive.shape("w4.weight") == [1025]
    assert archive.numel("ident4.0") == 40 * 96
    assert f"{len(expected)} tensors" in repr(archive)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_decode_hands_the_golden_bytes_to_torch(archive, expected, dtype):
    torch_dtype, _ = DTYPES[dtype]
    for name, digests in expected.items():
        tensor = torch.from_dlpack(archive.decode(name, dtype, workers=3))
        assert tensor.dtype == torch_dtype, name
        assert list(tensor.shape) == digests[dtype]["shape"], name
        assert digest(raw(tensor)) == digests[dtype]["sha256"], name


def test_decode_into_fills_a_torch_tensor_in_place(archive, expected):
    for name, digests in expected.items():
        for dtype in ["float32", "bfloat16", "float16"]:
            torch_dtype, _ = DTYPES[dtype]
            shape = digests[dtype]["shape"]
            out = torch.full(shape, float("nan"), dtype=torch_dtype) if dtype != "float32" else torch.full(shape, -7.0)
            archive.decode_into(name, out, dtype, workers=2)
            assert digest(raw(out)) == digests[dtype]["sha256"], (name, dtype)
    # a view at an offset works too: only the view's bytes are written
    wide = torch.full([2048], 9.0, dtype=torch.float32)
    view = wide[3:1028]
    archive.decode_into("w4.weight", view, "float32")
    assert digest(raw(view)) == expected["w4.weight"]["float32"]["sha256"]
    assert torch.all(wide[:3] == 9.0) and torch.all(wide[1028:] == 9.0)


def test_decode_into_fills_numpy_buffers(archive, expected):
    out = np.empty(1025, dtype=np.float32)
    archive.decode_into("w4.weight", out, "float32")
    assert digest(out.tobytes()) == expected["w4.weight"]["float32"]["sha256"]
    half = np.empty(1025, dtype=np.float16)
    archive.decode_into("w4.weight", half, "float16")
    assert digest(half.tobytes()) == expected["w4.weight"]["float16"]["sha256"]
    # numpy has no bfloat16, so the output is plain bytes
    bytes_out = np.full(2050, 255, dtype=np.uint8)
    archive.decode_into("w4.weight", bytes_out, "bfloat16")
    assert digest(bytes_out.tobytes()) == expected["w4.weight"]["bfloat16"]["sha256"]


def test_decode_into_many_places_tensors_at_their_offsets(archive, expected):
    names = ["w4.weight", "ident4.2", "cheb.weight", "norm.weight", "pair.1", "mixed.0", "fitted.3"]
    sizes = [archive.numel(name) * 2 for name in names]
    gaps = [8, 0, 16, 4, 12, 2, 0]
    offsets, at = [], 16
    for size, gap in zip(sizes, gaps):
        offsets.append(at)
        at += size + gap
    out = np.full(at + 13, 0xA5, dtype=np.uint8)
    archive.decode_into_many(list(zip(names, offsets)), out, "bfloat16", workers=4)
    for name, size, offset in zip(names, sizes, offsets):
        assert digest(out[offset:offset + size].tobytes()) == expected[name]["bfloat16"]["sha256"], name
    untouched = np.ones(len(out), dtype=bool)
    for size, offset in zip(sizes, offsets):
        untouched[offset:offset + size] = False
    assert np.all(out[untouched] == 0xA5)
    # a torch tensor as the destination, with the pieces given in any order
    order = [4, 0, 6, 2, 5, 1, 3]
    tensor = torch.empty(len(out), dtype=torch.uint8)
    pieces = [(names[i], offsets[i]) for i in order]
    archive.decode_into_many(pieces, tensor, "float16", workers=3)
    for i in order:
        got = tensor[offsets[i]:offsets[i] + archive.numel(names[i]) * 2].view(torch.float16)
        want = torch.from_dlpack(archive.decode(names[i], "float16"))
        assert torch.equal(got.view(torch.int16).reshape(-1), want.reshape(-1).view(torch.int16)), names[i]


def test_bad_destinations_and_pieces_are_refused(archive):
    with pytest.raises(KeyError):
        archive.decode_into("no.such.tensor", torch.empty(4, dtype=torch.float32), "float32")
    with pytest.raises(ValueError, match="fewer than"):
        archive.decode_into("w4.weight", torch.empty(4, dtype=torch.float32), "float32")
    with pytest.raises(ValueError, match="fewer than"):
        archive.decode_into("w4.weight", torch.empty(4, dtype=torch.float32), "float32")
    with pytest.raises(ValueError, match="torch.bfloat16 tensor, not torch.float16"):
        archive.decode_into("w4.weight", torch.empty(1025, dtype=torch.bfloat16), "float16")
    with pytest.raises(ValueError, match="torch.float32 tensor, not torch.bfloat16"):
        archive.decode_into("w4.weight", torch.empty(4100, dtype=torch.float32), "bfloat16")
    with pytest.raises(BufferError):
        archive.decode_into("w4.weight", b"0" * 8192, "float32")  # immutable bytes
    with pytest.raises((BufferError, ValueError)):
        archive.decode_into("w4.weight", np.empty((64, 32), dtype=np.float32).T, "float32")  # not contiguous
    with pytest.raises(ValueError, match="not contiguous"):
        archive.decode_into("w4.weight", torch.empty(64, 32, dtype=torch.float32).t(), "float32")
    with pytest.raises(ValueError, match="overlap"):
        archive.decode_into_many([("w4.weight", 0), ("w4.weight", 8)], torch.empty(8192, dtype=torch.uint8), "float16")
    with pytest.raises(ValueError, match="not aligned"):
        archive.decode_into_many([("w4.weight", 3)], torch.empty(8192, dtype=torch.uint8), "float16")
    with pytest.raises(ValueError, match="fewer than"):
        archive.decode_into_many([("w4.weight", 8000)], torch.empty(8192, dtype=torch.uint8), "float16")
    with pytest.raises(KeyError):
        archive.decode_into_many([("w4.weight", 0), ("nope", 4096)], torch.empty(8192, dtype=torch.uint8), "float16")
    with pytest.raises(ValueError, match="unknown output dtype"):
        archive.decode_into("w4.weight", torch.empty(4100, dtype=torch.uint8), "int8")
    with pytest.raises(ValueError, match="output dtype"):
        archive.decode("w4.weight", "int8")


def test_a_member_can_be_evaluated_at_another_depth(archive):
    stored = torch.from_dlpack(archive.decode("ident4.1", "float32"))
    between = torch.from_dlpack(archive.decode("ident4.1", "float32", x=1.25))
    assert not torch.equal(stored, between)
    assert between.shape == stored.shape
    again = torch.empty(stored.shape, dtype=torch.float32)
    archive.decode_into("ident4.1", again, "float32", x=1.25)
    assert torch.equal(again, between)
    with pytest.raises(NotImplementedError):
        archive.decode("w4.weight", "float32", x=1.0)


def test_decoding_from_several_python_threads_gives_the_same_bytes(archive, expected):
    import threading

    names = [name for name in expected if archive.numel(name) > 200][:24]
    results: dict[str, torch.Tensor] = {}
    lock = threading.Lock()

    def work(chunk: list[str]) -> None:
        for name in chunk:
            tensor = torch.from_dlpack(archive.decode(name, "bfloat16", workers=2))
            with lock:
                results[name] = tensor

    threads = [threading.Thread(target=work, args=(names[i::4],)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for name in names:
        assert digest(raw(results[name])) == expected[name]["bfloat16"]["sha256"], name


def test_the_dlpack_handover_owns_and_releases_its_memory(archive, expected):
    holders = [torch.from_dlpack(archive.decode(name, "bfloat16")) for name in list(expected)[:20]]
    assert digest(raw(holders[3])) == expected[list(expected)[3]]["bfloat16"]["sha256"]
    del holders
    gc.collect()
    # a capsule nobody consumes is freed by its own side
    holder = archive.decode("w8.weight", "float32")
    capsule = holder.__dlpack__()
    assert "dltensor" in repr(capsule)
    del capsule, holder
    gc.collect()
    assert archive.tensor_names()  # the archive outlives all of it


def test_reads_curve_records():
    # waeq's loader asks by name, so an older module answers no by lacking it.
    assert woeq_native.reads_curve_records() is True


def test_the_record_archive_decodes_bit_for_bit():
    """Every tensor of the record archive — records of all three widths, a hybrid whose
    basis tensors carry records and a mixed one beside float16 knots, and the fallbacks
    — comes out with the bytes the Python decoder gave."""
    expected = json.loads((ROOT / "tests" / "golden" / "record.json").read_text())["tensors"]
    archive = woeq_native.Archive(str(RECORD_ARCHIVE))
    assert archive.verify() is True
    records = 0
    for want in expected:
        name = want["name"]
        out = torch.empty(want["shape"], dtype=torch.float32)
        archive.decode_into(name, out, "float32", workers=2)
        assert digest(raw(out)) == want["sha256"]["float32"], name
        tensor = torch.from_dlpack(archive.decode(name, "bfloat16", workers=3))
        assert digest(raw(tensor)) == want["sha256"]["bfloat16"], name
        records += want["curve_record"] > 0
    assert records == 14, "the archive's tensors whose curves are records"
