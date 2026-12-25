#!/usr/bin/env python3
"""Build the .basalt pack of Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) from the release's consolidated checkpoint.

    python amperite/sm86/tools/convert/mistral5_pack.py --src DIR --out models/Mistral5-Nano.basalt [--dry-run] [--force]

DIR holds params.json, consolidated.safetensors.index.json, the four consolidated-0000N-of-00004.safetensors and tekken.json.
Every tensor is carried as stored: nothing is requantised, rounded or dropped (the FP8 projections keep their BF16 values and
their `qscale_weight`).

Sections:
  meta                  JSON: arch "mistral5", the geometry, the tensor indexes of trunk, mtp and vision, the experts' layout
  params.json           the release's config, byte for byte
  tokenizer/tekken.json the release's tokenizer, byte for byte
  tokenizer/vocab.json, merges.txt, token_type.json   the same tokenizer as the engine's byte-level BPE tables (mistral5_tekken.py)
  tokenizer/tokenizer.json  {"pre": "tekken"}: names the pre-tokenizer
  tokenizer/chat_template.jinja  the Mistral 5 chat template (serve/models/mistral5_chat_template.jinja)
  experts               each routed expert as one blob (amperite/docs/mistral5/pack.md): w1 qs, w1 scales, w2 qs, w2 scales,
                        of the 28 MoE blocks in layer order, then the MTP block's
  experts.layout        one line a block: the checkpoint layer number (`mtp0` for the MTP block), the section offset, the blob bytes
  trunk                 every text tensor that is not an expert or an MTP or vision tensor, 4096-byte aligned
  mtp                   the MTP block's tensors except its experts, and mtp_linear and the mtp norms
  vision                the vision encoder, the patch merger, the projector norm and the adapter
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))

from mistral5_tekken import TekkenError, tables as tekken_tables  # noqa: E402

ARCH = "mistral5"
N_EXPERT = 512
LATENT = 768
FFN = 4096
VISION_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
EXPERT_PARTS = (  # (tensor suffix, dtype, rows, row bytes)
    ("w1.weight", "U8", FFN, LATENT // 2),
    ("w1.weight_scale", "U8", FFN, LATENT // 32),
    ("w2.weight", "U8", LATENT, FFN // 2),
    ("w2.weight_scale", "U8", LATENT, FFN // 32),
)
BLOB_BYTES = sum(r * b for _, _, r, b in EXPERT_PARTS)


class PackError(Exception):
    pass


def blocks(pattern: str) -> list[dict]:
    """The blocks of a hybrid layer pattern: a mixer (M or *) and the feed-forward (- or E) that follows it."""
    out: list[dict] = []
    for i, c in enumerate(pattern):
        if c in "M*":
            out.append({"mixer": c, "mixer_layer": i, "ffn": None, "ffn_layer": None})
        elif c in "-E" and out and out[-1]["ffn"] is None:
            out[-1]["ffn"] = c
            out[-1]["ffn_layer"] = i
        else:
            raise PackError(f"unexpected {c!r} at sublayer {i} of hybrid_layer_pattern")
    return out


def moe_layers(pattern: str) -> list[int]:
    """The checkpoint layer numbers of the MoE blocks: their tensors sit under the mixer's sublayer."""
    return [b["mixer_layer"] for b in blocks(pattern) if b["ffn"] == "E"]


def section_of(name: str) -> str | None:
    """The section a non-expert tensor goes to; None for a routed expert (they go to `experts`)."""
    if ".experts." in name:
        return None
    if name.startswith(VISION_PREFIXES):
        return "vision"
    if name.startswith("mtp_"):
        return "mtp"
    return "trunk"


def check_params(p: dict) -> None:
    want = {"dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
            "vocab_size": 262144, "tied_embeddings": False}
    bad = [f"{k}: {p.get(k)} (expected {v})" for k, v in want.items() if p.get(k) != v]
    moe = p.get("moe", {})
    for k, v in {"num_experts": N_EXPERT, "num_experts_per_tok": 10, "expert_hidden_dim": FFN, "expert_latent_dim": LATENT,
                 "num_shared_experts": 1}.items():
        if moe.get(k) != v:
            bad.append(f"moe.{k}: {moe.get(k)} (expected {v})")
    pat = p.get("hybrid_layer_pattern", "")
    if len(pat) != p.get("n_layers"):
        bad.append(f"hybrid_layer_pattern has {len(pat)} sublayers, n_layers is {p.get('n_layers')}")
    if p.get("gdp", {}).get("num_householder") != 3 or p.get("residual", {}).get("wide_residual", {}).get("num_residuals") != 3:
        bad.append("gdp.num_householder and residual.wide_residual.num_residuals must be 3")
    if bad:
        raise PackError("params.json is not Mistral 5 Nano's: " + "; ".join(bad))


def read_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        out[name] = (str(path), base + a, b - a, info["dtype"], info["shape"])
    return out


def index_tensors(src: Path) -> dict:
    idx = json.loads((src / "consolidated.safetensors.index.json").read_text())["weight_map"]
    places: dict = {}
    for shard in sorted(set(idx.values())):
        h = read_header(src / shard)
        for name, place in h.items():
            if idx.get(name) != shard:
                raise PackError(f"{name} is in {shard} but the index says {idx.get(name)}")
            places[name] = place
    missing = set(idx) - set(places)
    if missing:
        raise PackError(f"{len(missing)} indexed tensors are not in their shards, e.g. {sorted(missing)[0]}")
    return places


def expert_places(places: dict, prefix: str, expert: int) -> list[tuple[str, int, int]]:
    """(path, offset, bytes) of the four parts of one expert, shapes checked."""
    out = []
    for suffix, dtype, rows, row_bytes in EXPERT_PARTS:
        name = f"{prefix}.experts.{expert}.{suffix}"
        if name not in places:
            raise PackError(f"missing tensor {name}")
        path, off, size, dt, shape = places[name]
        if dt != dtype or list(shape) != [rows, row_bytes] or size != rows * row_bytes:
            raise PackError(f"{name}: {dt} {shape}, expected {dtype} [{rows}, {row_bytes}]")
        out.append((path, off, size))
    return out


def expert_blocks(pattern: str, has_mtp: bool) -> list[tuple[str, str]]:
    """(label, tensor prefix) of the blocks whose experts are packed, in section order."""
    out = [(str(i), f"layers.{i}") for i in moe_layers(pattern)]
    if has_mtp:
        out.append(("mtp0", "mtp_layers.0"))
    return out


def layout_text(rows: list[tuple[str, int]]) -> bytes:
    lines = [f"# experts v1: layer offset blob_bytes (n_expert {N_EXPERT}, blob {BLOB_BYTES})"]
    lines += [f"{label} {off} {BLOB_BYTES}" for label, off in rows]
    return ("\n".join(lines) + "\n").encode()


def expert_chunks(places: dict, blocks_: list[tuple[str, str]]):
    """The experts section as one blob a chunk, reading each part from its shard."""
    handles: dict[str, object] = {}
    try:
        for _, prefix in blocks_:
            for e in range(N_EXPERT):
                parts = expert_places(places, prefix, e)
                buf = bytearray()
                for path, off, size in parts:
                    f = handles.get(path) or handles.setdefault(path, open(path, "rb"))
                    f.seek(off)
                    data = f.read(size)
                    if len(data) != size:
                        raise PackError(f"{path}: short read at {off}")
                    buf += data
                yield bytes(buf)
    finally:
        for f in handles.values():
            f.close()


def chat_template() -> bytes:
    """The Mistral 5 chat template shipped in the pack's tokenizer/ directory."""
    for p in Path(__file__).resolve().parents:
        f = p / "serve/models/mistral5_chat_template.jinja"
        if f.is_file():
            return f.read_text(encoding="utf-8").encode("utf-8")
    raise PackError("serve/models/mistral5_chat_template.jinja not found")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--dry-run", action="store_true", help="check and plan, write nothing")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args(argv)
    src = Path(a.src)
    try:
        params = json.loads((src / "params.json").read_text(encoding="utf-8"))
        check_params(params)
        places = index_tensors(src)
        pattern = params["hybrid_layer_pattern"]
        has_mtp = any(n.startswith("mtp_layers.0.experts.") for n in places)
        eblocks = expert_blocks(pattern, has_mtp)
        for _, prefix in eblocks:  # every expert's shapes, before anything is written
            for e in range(N_EXPERT):
                expert_places(places, prefix, e)
        groups: dict[str, list[str]] = {"trunk": [], "mtp": [], "vision": []}
        for n in sorted(places):
            s = section_of(n)
            if s:
                groups[s].append(n)
        if not (src / "tekken.json").is_file():
            raise PackError("tekken.json is missing")
        tekken_tables(json.loads((src / "tekken.json").read_text(encoding="utf-8")))
    except (PackError, TekkenError, KeyError, OSError, ValueError) as err:
        print(f"mistral5_pack: {err}", file=sys.stderr)
        return 1

    total_experts = len(eblocks) * N_EXPERT * BLOB_BYTES
    print(f"experts: {len(eblocks)} blocks x {N_EXPERT}, {total_experts / 2**30:.2f} GiB")
    for s, names in groups.items():
        print(f"{s}: {len(names)} tensors, {sum(places[n][2] for n in names) / 2**30:.2f} GiB")
    if a.dry_run:
        return 0
    if os.path.exists(a.out) and not a.force:
        print(f"mistral5_pack: {a.out} exists (use --force)", file=sys.stderr)
        return 1

    from model_file import ModelWriter  # noqa: E402

    w = ModelWriter(a.out)
    w.add_file("params.json", str(src / "params.json"))
    w.add_file("tokenizer/tekken.json", str(src / "tekken.json"))
    vocab, merges, types = tekken_tables(json.loads((src / "tekken.json").read_text(encoding="utf-8")))
    w.add_bytes("tokenizer/vocab.json", vocab.encode("utf-8"))
    w.add_bytes("tokenizer/merges.txt", merges.encode("utf-8"))
    w.add_bytes("tokenizer/token_type.json", types.encode("utf-8"))
    w.add_bytes("tokenizer/tokenizer.json", json.dumps({"pre": "tekken"}).encode("utf-8"))   # names the engine's pre-tokenizer
    w.add_bytes("tokenizer/chat_template.jinja", chat_template())
    print("writing experts ...", flush=True)
    w.add_chunks("experts", expert_chunks(places, eblocks))
    w.add_bytes("experts.layout", layout_text([(label, i * N_EXPERT * BLOB_BYTES) for i, (label, _) in enumerate(eblocks)]))
    index = {}
    for s in ("trunk", "mtp", "vision"):
        print(f"writing {s} ...", flush=True)
        names = groups[s]
        offsets = w.add_parts(s, [(places[n][0], places[n][1], places[n][2]) for n in names])
        index[s] = {n: {"dtype": places[n][3], "shape": places[n][4], "offset": o, "bytes": places[n][2]}
                    for n, o in zip(names, offsets)}
    meta = {"arch": ARCH, "name": a.name or "Mistral 5 Nano (NemoChonk 95B-A7B Preview)", "config": params,
            "experts": {"blocks": [label for label, _ in eblocks], "n_expert": N_EXPERT, "latent": LATENT, "ffn": FFN,
                        "blob_bytes": BLOB_BYTES, "format": "mxfp4_planar"},
            "tensors": index}
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
