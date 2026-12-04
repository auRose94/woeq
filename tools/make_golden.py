"""Write the golden files the Rust tests check the decoder against.

    PYTHONPATH=/path/to/waeq/src python3 tools/make_golden.py

Everything here comes from the Python package: its math ops give the unit vectors,
and its encoders and decoders give a small archive (`small.waeq`) together with the
SHA-256 of every tensor it decodes to, in each output dtype. The Rust decoder must
reproduce those bytes exactly, except for a trajectory evaluated between its knots,
where the Python weights come from a float32 LAPACK solve (those are kept as float32
values to compare within a tolerance).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from waeq.codecs import decode_tensor, decode_trajectory_at, encode_tensor, encode_trajectory
from waeq.container import WaeqReader, WaeqWriter
from waeq.math_ops import chebyshev_eval_clenshaw, normalize_coords, pack_bits, pchip_eval, unpack_bits
from waeq.codecs.layer_trajectory import _basis_weights_at_x
from waeq.types import CodecConfig

OUT = Path(__file__).resolve().parent.parent / "tests" / "golden"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def f32_bits(values) -> list[int]:
    return [int(b) for b in np.asarray(values, dtype=np.float32).view(np.uint32)]


def f16_bits(values) -> list[int]:
    return [int(b) & 0xFFFF for b in np.asarray(values, dtype=np.float16).view(np.uint16)]


def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.float32:
        return t.numpy().tobytes()
    return t.view(torch.int16).numpy().tobytes()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unit_vectors() -> dict:
    rng = np.random.default_rng(2026)
    # The knots and coefficients below come from torch's global generator: seed it, or
    # every run of this tool writes a different file.
    torch.manual_seed(2026)
    out: dict = {}

    # linspace over every level count a bit width gives, and a few odd sizes.
    out["linspace"] = {str(n): f32_bits(torch.linspace(-1.0, 1.0, n, dtype=torch.float32)) for n in [2, 3, 4, 5, 8, 16, 32, 64, 128, 256]}

    # float32 -> bfloat16 / float16: random mantissas in every exponent, exact ties, and the ends of the range.
    exps = rng.integers(0, 256, size=24_000, dtype=np.uint32)
    mant = rng.integers(0, 1 << 23, size=24_000, dtype=np.uint32)
    bits = (exps << 23) | mant
    bits[::5] = (exps[::5] << 23) | (rng.integers(0, 1 << 7, size=(24_000 + 4) // 5, dtype=np.uint32) << 16) | 0x8000  # bf16 ties
    bits[1::11] = (exps[1::11] << 23) | (rng.integers(0, 1 << 13, size=(24_000 + 10) // 11, dtype=np.uint32) << 10) | 0x1000  # f16 ties
    bits = np.concatenate([bits, np.array([0, 0x80000000, 0x3F800000, 0x7F800000, 0xFF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x477FE000, 0x477FFF00, 0x477FFF80, 0x47800000, 0x387FC000, 0x33000000, 0x33800000, 0x00800000, 0x00000001, 0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FFFFFFF], dtype=np.uint32)])
    bits = bits[~(((bits >> 23) & 0xFF == 255) & ((bits & 0x7FFFFF) != 0))]  # NaNs: torch's bf16 cast has its own canon for them
    x = torch.from_numpy(bits.view(np.float32).copy())
    out["cast"] = {
        "f32_bits": [int(b) for b in bits],
        "bf16": [int(v) & 0xFFFF for v in x.to(torch.bfloat16).view(torch.int16).numpy()],
        "f16": [int(v) & 0xFFFF for v in x.to(torch.float16).view(torch.int16).numpy()],
    }

    # bit unpacking at every width, with lengths that do not fill the last byte or group.
    out["unpack"] = []
    for bits_wide in range(1, 9):
        for count in [1, 3, 7, 8, 9, 64, 1000, 1001]:
            packed = bytes(rng.integers(0, 256, size=(count * bits_wide + 7) // 8 + 3, dtype=np.uint8))
            out["unpack"].append({"bits": bits_wide, "n": count, "data": packed.hex(), "out": unpack_bits(packed, count, bits_wide).tobytes().hex()})
        fields = rng.integers(0, 1 << bits_wide, size=777, dtype=np.uint8)
        packed = pack_bits(fields, bits_wide)
        out["unpack"].append({"bits": bits_wide, "n": 777, "data": packed.hex(), "out": fields.tobytes().hex()})

    # PCHIP levels: knots placed as the encoder places them, pages of random float16 knots.
    out["pchip"] = []
    for bits_wide in range(1, 9):
        levels = 1 << bits_wide
        for knots in sorted({2, 3, 8, levels}):
            x_knots = normalize_coords(knots)
            y = (torch.randn(24, knots, dtype=torch.float32) * 0.05).to(torch.float16)
            y[:, :] = torch.sort(y.float(), dim=-1).values.half()  # monotone pages, as the encoder stores them
            y[0, :] = y[0, 0]  # a flat page
            y[1, 1:-1] = y[1, :1]  # flat middle: zero interior slopes
            u_grid = normalize_coords(levels)
            out["pchip"].append({
                "bits": bits_wide,
                "x_knots": f32_bits(x_knots),
                "y_f16": f16_bits(y.reshape(-1)),
                "levels": f32_bits(pchip_eval(x_knots, y.float(), u_grid).reshape(-1)),
            })

    # Chebyshev levels through Clenshaw's recurrence, as the quantile_curve codec stores them.
    out["chebyshev"] = []
    for bits_wide in [2, 4, 5, 8]:
        for degree in [0, 1, 3, 7]:
            coeffs = (torch.randn(12, degree + 1, dtype=torch.float32) * 0.05).to(torch.float16)
            u_grid = normalize_coords(1 << bits_wide)
            out["chebyshev"].append({
                "bits": bits_wide,
                "coeffs_f16": f16_bits(coeffs.reshape(-1)),
                "levels": f32_bits(chebyshev_eval_clenshaw(coeffs.float(), u_grid).reshape(-1)),
            })

    # Trajectory weights of a spline: on the knots (unit vectors) and between them.
    out["spline_weights"] = []
    for x_knots in ([0.0, 1.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 4.0, 5.0, 8.0], [0.0, 0.37, 1.9, 2.2, 3.0, 6.5, 7.0, 9.75, 12.0], list(np.linspace(0.0, 47.0, 47))):
        meta = {"trajectory_mode": "spline", "num_layers": len(x_knots), "x_knots": [float(v) for v in x_knots]}
        for extrapolate in ["clamp", "linear", "cubic"]:
            m = dict(meta, extrapolate=extrapolate)
            for x in [x_knots[0], x_knots[-1], x_knots[1] if len(x_knots) > 1 else x_knots[0], 0.5, 1.37, 2.999, float(x_knots[-1]) + 1.5, -2.25]:
                out["spline_weights"].append({"x_knots": [float(v) for v in x_knots], "x": x, "extrapolate": extrapolate, "weights": f32_bits(_basis_weights_at_x(m, x))})

    # Chebyshev trajectory weights: the Vandermonde row of the normalized depth.
    out["chebyshev_weights"] = []
    for (num_layers, degree, x_min, x_max) in [(5, 3, 0.0, 4.0), (48, 47, 0.0, 62.0), (1, 2, 0.0, 0.0), (9, 8, 0.0, 0.0)]:
        meta = {"trajectory_mode": "chebyshev", "degree": degree, "num_layers": num_layers, "x_min": x_min, "x_max": x_max}
        for x in [0.0, 1.0, 2.5, 3.0, 4.0, 7.3, -1.0]:
            out["chebyshev_weights"].append({"meta": meta, "x": x, "weights": f32_bits(_basis_weights_at_x(meta, x))})
    return out


def cfg(codec="hybrid", **kwargs) -> CodecConfig:
    base = dict(trajectory_mode="spline", trajectory_ratio=1.0, hybrid_sub_codec="spline_quantile", x_spacing="uniform", extrapolate="linear")
    return CodecConfig(codec=codec, **(base | kwargs))


def source(*shape, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator, dtype=torch.float32) * 0.05).to(torch.bfloat16)


def small_archive(path: Path) -> dict:
    """Encode a little of everything the decoder supports, and hash what Python decodes."""
    writer = WaeqWriter(
        codec_config=cfg(bits=4),
        model_config={"model_type": "golden", "hidden_size": 96},
        tokenizer_files={"tokenizer_config.json": "e30="},
        tied_weights={"lm_head.weight": "embed.weight"},
    )
    tensors: list[tuple[str, torch.Tensor]] = []

    def standalone(name: str, tensor: torch.Tensor, config: CodecConfig) -> None:
        writer.add_blob(encode_tensor(name, tensor, config), kind="tensor")
        tensors.append((name, tensor))

    def trajectory(name: str, layers: list[torch.Tensor], config: CodecConfig, **kwargs) -> None:
        blob = encode_trajectory(name, layers, config, **kwargs)
        writer.add_blob(blob, kind="trajectory", member_names=tuple(f"{name}.{i}" for i in range(len(layers))))
        tensors.extend((f"{name}.{i}", layer) for i, layer in enumerate(layers))

    # passthrough: a bias, a small matrix, a scalar and a one-element vector
    standalone("norm.weight", source(513, seed=1), cfg("passthrough"))
    standalone("small.weight", source(7, 3, seed=2), cfg("passthrough"))
    standalone("scalar", source(seed=3).reshape(()), cfg("passthrough"))
    standalone("one.weight", source(1, seed=4), cfg("passthrough"))

    # spline_quantile pages at every width, including pages that do not fill whole bytes
    standalone("w1.weight", source(1001, seed=10), cfg("spline_quantile", bits=1))
    standalone("w2.weight", source(33, 129, seed=11), cfg("spline_quantile", bits=2))
    standalone("w3.weight", source(5, seed=12), cfg("spline_quantile", bits=3))
    standalone("w4.weight", source(1025, seed=13), cfg("spline_quantile", bits=4))
    standalone("w5.weight", source(13, seed=14), cfg("spline_quantile", bits=5))
    standalone("w6.weight", source(2, 3, 511, seed=15), cfg("spline_quantile", bits=6))
    standalone("w7.weight", source(3, seed=16), cfg("spline_quantile", bits=7))
    standalone("w8.weight", source(900, seed=17), cfg("spline_quantile", bits=8))
    standalone("narrow_pages.weight", source(50, 50, seed=18), cfg("spline_quantile", bits=4, page_size=37))
    standalone("empty.weight", torch.empty(0, 16, dtype=torch.bfloat16), cfg("spline_quantile", bits=4))
    # standalone tensors of a hybrid configuration take its page codec
    standalone("emb.weight", source(40, 96, seed=19), cfg(bits=6))
    # rows of two and a half pages: pages that lie whole inside rows that do not start on one
    standalone("wide.weight", source(9, 1280, seed=22), cfg("spline_quantile", bits=4))
    # rows of whole pages, for the kernel that takes eight rows at a time: one page a row, an
    # even and an odd number of pages, and last runs of fewer than eight rows, at each width
    # it takes, where from five bits an element can straddle the word a thread reads
    standalone("whole_one.weight", source(20, 512, seed=23), cfg("spline_quantile", bits=4))
    standalone("whole_even.weight", source(9, 1024, seed=24), cfg("spline_quantile", bits=4))
    standalone("whole_odd.weight", source(13, 1536, seed=25), cfg("spline_quantile", bits=4))
    standalone("whole3_odd.weight", source(13, 1536, seed=26), cfg("spline_quantile", bits=3))
    standalone("whole5_odd.weight", source(13, 1536, seed=27), cfg("spline_quantile", bits=5))
    standalone("whole6_one.weight", source(20, 512, seed=28), cfg("spline_quantile", bits=6))
    standalone("whole6_even.weight", source(9, 1024, seed=29), cfg("spline_quantile", bits=6))
    standalone("whole6_odd.weight", source(13, 1536, seed=30), cfg("spline_quantile", bits=6))
    # rows of two and a half pages, which end inside a page: a row and the next fill whole
    # pages, so the kernel takes the two together, and the page they share holds the end of one
    # and the start of the other; with last runs of fewer than eight
    standalone("pair3.weight", source(16, 1280, seed=31), cfg("spline_quantile", bits=3))
    standalone("pair4.weight", source(20, 768, seed=32), cfg("spline_quantile", bits=4))
    standalone("pair5.weight", source(24, 1280, seed=33), cfg("spline_quantile", bits=5))
    standalone("pair6.weight", source(16, 768, seed=34), cfg("spline_quantile", bits=6))

    # the older Chebyshev page codec
    standalone("cheb.weight", source(77, 130, seed=20), cfg("quantile_curve", bits=4))
    standalone("cheb5.weight", source(515, seed=21), cfg("quantile_curve", bits=5))

    # identity spline trajectories: one basis tensor per layer, each decoded at its own knot
    trajectory("ident4", [source(40, 96, seed=s) for s in (30, 31, 32, 33)], cfg(bits=4))
    trajectory("ident6", [source(50, 64, seed=s) for s in (40, 41, 42)], cfg(bits=6))
    trajectory("pair", [source(20, 20, seed=s) for s in (50, 51)], cfg(bits=3))
    trajectory("chebsub", [source(24, 40, seed=s) for s in (60, 61, 62, 63)], cfg(bits=5, hybrid_sub_codec="quantile_curve"))
    # mixed precision per basis tensor
    trajectory("mixed", [source(24, 40, seed=s) for s in (70, 71, 72)], cfg(bits=4), sub_configs=[cfg(bits=3), cfg(bits=5), cfg(bits=8)])
    # arc-length spacing: the knots are not integers, but every member still sits on one
    trajectory("arc", [source(24, 40, seed=s) for s in (80, 81, 82)], cfg(bits=4, x_spacing="arc_length"))
    # fitted trajectories: fewer knots than layers, so members fall between knots
    trajectory("fitted", [source(24, 40, seed=s) for s in (90, 91, 92, 93)], cfg(bits=4, trajectory_ratio=0.5))
    trajectory("fitted_clamp", [source(24, 40, seed=s) for s in (94, 95, 96, 97)], cfg(bits=4, trajectory_ratio=0.5, extrapolate="clamp"))
    trajectory("fitted_cheb", [source(24, 40, seed=s) for s in (98, 99, 100, 101)], cfg(bits=4, trajectory_mode="chebyshev", trajectory_ratio=0.5))
    # basis tensors stored as plain floats
    trajectory("layers_cheb", [source(16, 32, seed=s) for s in (110, 111, 112, 113)], cfg("layer_chebyshev", trajectory_mode="chebyshev", trajectory_ratio=0.5))
    trajectory("layers_spline", [source(16, 32, seed=s) for s in (120, 121, 122, 123)], cfg("layer_spline", trajectory_ratio=1.0))

    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = writer.finalize(path, summary_metrics={"golden": True})

    expected: dict = {"payload_sha256": manifest.sha256, "tensors": {}, "between": []}
    (OUT / "between").mkdir(parents=True, exist_ok=True)
    with WaeqReader(path) as reader:
        assert reader.verify_checksum()
        for entry in reader.manifest.entries:
            blob = reader.read_blob(entry)
            names = entry.member_names if entry.kind == "trajectory" else (entry.name,)
            for index, name in enumerate(names):
                x = float(blob.meta["x_coords"][index]) if entry.kind == "trajectory" else None
                digests = {}
                for dtype_name, dtype in DTYPES.items():
                    tensor = decode_trajectory_at(blob, x, dtype=dtype) if x is not None else decode_tensor(blob, dtype=dtype)
                    digests[dtype_name] = {"sha256": sha(tensor_bytes(tensor)), "shape": list(tensor.shape)}
                expected["tensors"][name] = digests
        # members evaluated away from their knots, and past the ends
        for entry in reader.manifest.entries:
            if entry.kind != "trajectory" or entry.meta["num_basis"] > 6:
                continue
            blob = reader.read_blob(entry)
            top = float(blob.meta["num_layers"] - 1)
            for x in [-1.5, 0.0, 0.5, 1.25, top / 2.0, top - 0.25, top, top + 2.0]:
                tensor = decode_trajectory_at(blob, x, dtype=torch.float32)
                file = f"between/{len(expected['between']):03d}.f32"
                (OUT / file).write_bytes(tensor_bytes(tensor))
                expected["between"].append({"entry": entry.name, "x": x, "file": file, "shape": list(tensor.shape)})
    return expected


def fit_cases() -> list[dict]:
    """Pages fitted by `fit_spline_quantile_pages` at several widths, knot counts, page lengths
    and refinement counts: the knots and coordinates the Rust encoder must write again."""
    from waeq.math_ops import fit_spline_quantile_pages

    torch.manual_seed(7)
    cases = []
    for bits, knots, page_len, iters in [
        (4, 8, 512, 10), (6, 8, 512, 10), (2, 2, 512, 10), (5, 4, 512, 10), (4, 8, 100, 3),
        (8, 8, 512, 0), (4, 3, 64, 10), (3, 8, 512, 10), (4, 16, 512, 10),
    ]:
        pages = []
        for _ in range(2):
            pages.append(torch.randn(page_len) * 0.02)
            pages.append(torch.randn(page_len) * 0.02 + 0.05 * (torch.rand(page_len) < 0.03) * torch.randn(page_len))
            pages.append(torch.rand(page_len) * 2 - 1)
            pages.append(torch.round(torch.randn(page_len) * 4) / 4)
            pages.append(torch.full((page_len,), 0.125))
            pages.append(torch.cat([torch.randn(page_len - 1) * 0.01, torch.tensor([40.0])]))
        work = torch.stack(pages).to(torch.bfloat16).float().contiguous()
        x_knots, y_knots, q_idx = fit_spline_quantile_pages(work, bits=bits, num_knots=knots, lloyd_iters=iters)
        cases.append({
            "bits": bits, "knots": knots, "page_len": page_len, "lloyd_iters": iters,
            "pages": f32_bits(work.reshape(-1)),
            "x_knots": f32_bits(x_knots),
            "y_knots": f16_bits(y_knots.reshape(-1).to(torch.float16)),
            "idx": [int(v) for v in q_idx.reshape(-1).tolist()],
        })
    return cases


def tiny_checkpoint() -> int:
    """A small checkpoint in the shape of a Hugging Face model, and the archive the Python
    encoder writes from it: what the Rust encoder has to write again, byte for byte.

    Three layers, so that the grouping of a layer's tensors into trajectories has members
    to join; two shapes under one role, which the grouping names apart; a tied embedding;
    1-D tensors and a scalar, which pass through; integer tensors among them, cast to
    float16 as any 1-D tensor is; pages shorter than a page, one exactly a page long and
    one that needs padding.
    """
    from safetensors.torch import save_file

    from waeq.encoder import encode_safetensors_model

    root = OUT / "checkpoint"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir()
    tensors = {"model.embed_tokens.weight": source(40, 16, seed=200), "model.norm.weight": source(16, seed=201)}
    seed = 210
    for layer in range(3):
        tag = f"model.layers.{layer}"
        seed += 1
        tensors[f"{tag}.self_attn.q_proj.weight"] = source(16, 16, seed=seed)
        seed += 1
        tensors[f"{tag}.self_attn.k_proj.weight"] = source(8, 16, seed=seed)
        seed += 1
        tensors[f"{tag}.self_attn.v_proj.weight"] = source(16 if layer < 2 else 12, 16, seed=seed)
        seed += 1
        tensors[f"{tag}.mlp.gate_proj.weight"] = source(32, 16, seed=seed)
        seed += 1
        tensors[f"{tag}.mlp.down_proj.weight"] = source(16, 32, seed=seed)
        seed += 1
        tensors[f"{tag}.input_layernorm.weight"] = source(16, seed=seed)
    tensors["model.layers.0.self_attn.softmax_offset"] = source(16, seed=240)
    tensors["model.layers.0.mlp.act_scale"] = source(seed=241).reshape(())
    # Head offsets past what float16 holds, as Qwen4 keeps them; a count; a byte flag.
    tensors["model.layers.0.ple.heads_offsets"] = torch.tensor([0, 211, 160_003_584, 1 << 62, -5], dtype=torch.int64)
    tensors["model.layers.0.ple.heads_vocab_sizes"] = torch.tensor([211, 223, 227, 229], dtype=torch.int32)
    tensors["model.layers.0.ple.flags"] = torch.tensor([0, 1, 2, 255], dtype=torch.uint8)
    save_file(tensors, str(root / "model.safetensors"))
    (root / "config.json").write_text(json.dumps({
        "architectures": ["TinyForCausalLM"], "model_type": "tiny", "hidden_size": 16,
        "num_hidden_layers": 3, "tie_word_embeddings": True,
    }, indent=2) + "\n")
    for name, text in [
        ("tokenizer_config.json", '{"model_max_length": 64}\n'),
        ("tokenizer.json", "{}\n"),
        ("generation_config.json", '{"do_sample": false}\n'),
        ("chat_template.jinja", "{{ messages }}\n"),
    ]:
        (root / name).write_text(text)
    archive = OUT / "checkpoint.waeq"
    encode_safetensors_model(
        root, archive,
        cfg("hybrid", trajectory_mode="spline", hybrid_sub_codec="spline_quantile", bits=4),
        device="cpu", compute_metrics=False,
    )
    return archive.stat().st_size


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    unit = unit_vectors()
    (OUT / "unit.json").write_text(json.dumps(unit, separators=(",", ":")))
    cases = fit_cases()
    (OUT / "fit.json").write_text(json.dumps(cases, separators=(",", ":")))
    expected = small_archive(OUT / "small.waeq")
    (OUT / "small.json").write_text(json.dumps(expected, indent=1) + "\n")
    checkpoint = tiny_checkpoint()
    size = (OUT / "small.waeq").stat().st_size
    print(f"checkpoint.waeq: {checkpoint:,} bytes; " + f"wrote unit.json ({(OUT / 'unit.json').stat().st_size:,} bytes), fit.json ({len(cases)} cases, "
          f"{(OUT / 'fit.json').stat().st_size:,} bytes), small.waeq ({size:,} bytes), "
          f"{len(expected['tensors'])} tensors and {len(expected['between'])} between-knot evaluations")


if __name__ == "__main__":
    sys.exit(main())
