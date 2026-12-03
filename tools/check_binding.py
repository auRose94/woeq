"""Decode a reference sample of a real archive through the Python binding and compare hashes.

    PYTHONPATH=target/python python3 tools/check_binding.py ARCHIVE HASHES.json [--workers N]

`HASHES.json` comes from `tools/archive_hashes.py`, which decoded the same tensors with
the Python package. Every tensor is decoded here with `decode_into_many` on N threads,
straight into one torch tensor, and hashed: all of them must match. `--cli` also times
the Rust command line on the same pieces, for a like-for-like number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

import woeq_native


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive")
    parser.add_argument("hashes")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    reference = json.loads(Path(args.hashes).read_text())["hashes"]
    archive = woeq_native.Archive(args.archive)
    print(f"{archive!r}")

    names = list(reference)
    sizes = [archive.numel(name) * 2 for name in names]
    offsets, at = [], 0
    for size in sizes:
        offsets.append(at)
        at += size
    total = torch.empty(at, dtype=torch.uint8)

    started = time.perf_counter()
    archive.decode_into_many(list(zip(names, offsets)), total, args.dtype, workers=args.workers)
    seconds = time.perf_counter() - started

    raw = total.numpy()
    mismatches = [
        name
        for name, offset, size in zip(names, offsets, sizes)
        if hashlib.sha256(raw[offset:offset + size].tobytes()).hexdigest() != reference[name]
    ]
    elements = sum(archive.numel(name) for name in names)
    print(
        f"decode_into_many: {len(names)} tensors, {elements / 1e9:.2f} G elements as {args.dtype} "
        f"into {at / 2**30:.2f} GiB on {args.workers} threads in {seconds:.3f}s "
        f"({elements / 1e9 / seconds:.2f} G elements/s); mismatches: {len(mismatches)}"
    )
    for name in mismatches[:5]:
        print("  mismatch:", name)

    # the DLPack path on a few tensors, including the largest
    biggest = max(range(len(names)), key=lambda i: sizes[i])
    for index in [0, len(names) // 2, biggest]:
        name = names[index]
        tensor = torch.from_dlpack(archive.decode(name, args.dtype, workers=args.workers))
        digest = hashlib.sha256(tensor.view(torch.int16).numpy().tobytes()).hexdigest()
        ok = digest == reference[name]
        print(f"decode -> torch.from_dlpack: {name} {tuple(tensor.shape)} {tensor.dtype}: {'ok' if ok else 'MISMATCH'}")
        mismatches += [] if ok else [name]
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
