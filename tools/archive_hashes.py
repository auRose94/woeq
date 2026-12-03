"""Decode a sample of an archive's tensors with the Python decoder and record their hashes.

    PYTHONPATH=/path/to/waeq/src python3 tools/archive_hashes.py ARCHIVE OUT.json [--stride N]

Every Nth tensor of the archive is decoded on one thread through the same functions
the Python loader uses, in the dtype the models run in, and its SHA-256 written down;
the largest tensors are always included. `woeq bench --names OUT.names --hashes` then
decodes the very same tensors in Rust, and the two lists should be identical:

    diff <(jq -r '.hashes | to_entries[] | "\\(.value)  \\(.key)"' OUT.json | sort) \
         <(woeq bench ARCHIVE --names OUT.names --hashes 2>/dev/null | sort)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time

import torch

from waeq.codecs import decode_tensor, decode_trajectory_at
from waeq.container import WaeqReader


def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.float32:
        return t.numpy().tobytes()
    return t.view(torch.int16).numpy().tobytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive")
    parser.add_argument("out")
    parser.add_argument("--stride", type=int, default=64, help="take every Nth tensor")
    parser.add_argument("--largest", type=int, default=8, help="always take this many of the largest tensors")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    torch.set_num_threads(1)
    with WaeqReader(args.archive) as reader:
        pieces = []
        for entry in reader.manifest.entries:
            if entry.kind == "trajectory":
                pieces.extend((name, entry, index) for index, name in enumerate(entry.member_names))
            else:
                pieces.append((entry.name, entry, None))
        chosen = list(range(0, len(pieces), args.stride))
        for index in sorted(range(len(pieces)), key=lambda i: -math.prod(pieces[i][1].shape))[: args.largest]:
            if index not in chosen:
                chosen.append(index)

        hashes = {}
        elements = 0
        started = time.perf_counter()
        for count, index in enumerate(chosen, 1):
            name, entry, member = pieces[index]
            blob = reader.read_blob(entry)
            if member is None:
                tensor = decode_tensor(blob, dtype=dtype)
            else:
                x_coords = entry.meta.get("x_coords")
                x = float(x_coords[member]) if x_coords is not None else float(member)
                tensor = decode_trajectory_at(blob, x, dtype=dtype)
            hashes[name] = hashlib.sha256(tensor_bytes(tensor)).hexdigest()
            elements += tensor.numel()
            if count % 25 == 0 or count == len(chosen):
                print(f"[{count}/{len(chosen)}] {elements / 1e9:.2f} G elements, {time.perf_counter() - started:.1f}s", file=sys.stderr, flush=True)

    out = {"archive": args.archive, "dtype": args.dtype, "stride": args.stride, "hashes": hashes}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    with open(args.out.rsplit(".", 1)[0] + ".names", "w") as f:
        f.write("".join(f"{name}\n" for name in hashes))
    seconds = time.perf_counter() - started
    print(f"{len(hashes)} tensors, {elements / 1e9:.2f} G elements in {seconds:.1f}s on one thread "
          f"({1e9 * seconds / max(elements, 1):.2f} ns per element)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
