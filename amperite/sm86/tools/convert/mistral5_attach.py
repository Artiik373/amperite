#!/usr/bin/env python3
"""Add a section to a Mistral 5 Nano pack without moving or changing any other section.

    python amperite/sm86/tools/convert/mistral5_attach.py --mmproj mmproj.gguf --params params.json --into PACK.basalt --undo-dir DIR

--mmproj writes the `vision` section (the image encoder, `meta.tensors.vision`) from the model's own mmproj GGUF:
  * Q8_0 matrices are stored as the GGUF has them; q, k, v and gate, up are laid row after row, as one matrix.
  * patch_embd and the patch merger are F32 in the GGUF and BF16 in the pack; every value must be exact in BF16.
  * the norms stay F32.
config.vision_encoder is the block of the model's own params.json, checked against the GGUF.
`tools/model_file.py`'s append keeps the old header and meta in --undo-dir.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))

from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile, append_section  # noqa: E402

Q8_BLOCK = 34   # bytes of 32 values: an fp16 scale and 32 int8


def die(msg: str):
    raise SystemExit(f"mistral5_attach: {msg}")


class Gguf:
    def __init__(self, path: Path):
        self.file = GGUFFile(path)
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.tensors = {t.name: t for t in self.file.tensors}

    def meta(self, key: str):
        if key not in self.file.metadata:
            die(f"the mmproj lacks {key}")
        return self.file.metadata[key]

    def raw(self, name: str, kind: str, shape: list[int]) -> np.ndarray:
        """A tensor's bytes; `shape` is rows first (the GGUF's dims reversed)."""
        t = self.tensors.get(name)
        if t is None:
            die(f"the mmproj lacks {name}")
        if t.type_name != kind or list(reversed(t.shape)) != shape:
            die(f"{name} is {t.type_name} {list(reversed(t.shape))}, expected {kind} {shape}")
        n = int(np.prod(shape))
        if kind == "Q8_0" and n % 32 != 0:
            die(f"{name} has {n} values, not a multiple of 32 for Q8_0")
        size = {"F32": n * 4, "BF16": n * 2, "Q8_0": n // 32 * Q8_BLOCK}[kind]
        at = self.file.data_start + t.offset
        return np.asarray(self.data[at:at + size])

    def bf16(self, name: str, shape: list[int]) -> bytes:
        bits = self.raw(name, "F32", shape).view(np.uint32)
        if (bits & 0xFFFF).any():
            die(f"{name} has values that BF16 does not hold exactly")
        return (bits >> 16).astype(np.uint16).tobytes()


def vision_tensors(g: Gguf, n_embd: int):
    """(name, dtype, shape, bytes) of every tensor of the section."""
    if g.meta("general.architecture") != "clip" or g.meta("clip.projector_type") != "pixtral":
        die("not a pixtral mmproj")
    W = int(g.meta("clip.vision.embedding_length"))
    F = int(g.meta("clip.vision.feed_forward_length"))
    L = int(g.meta("clip.vision.block_count"))
    ps = int(g.meta("clip.vision.patch_size"))
    m = int(g.meta("clip.vision.spatial_merge_size"))
    if int(g.meta("clip.vision.projection_dim")) != n_embd:
        die(f"the mmproj projects to {g.meta('clip.vision.projection_dim')}, the model is {n_embd} wide")

    def q8(names, rows, cols):
        return b"".join(g.raw(n, "Q8_0", [r, cols]).tobytes() for n, r in zip(names, rows))

    def f32(name):
        return g.raw(name, "F32", [W]).tobytes()

    yield "v.patch_embd", "BF16", [W, 3, ps, ps], g.bf16("v.patch_embd.weight", [W, 3, ps, ps])
    yield "v.ln_pre", "F32", [W], f32("v.pre_ln.weight")
    for l in range(L):
        s, b = f"v.blk.{l}.", f"v.blk.{l}."
        yield b + "attn_qkv", "Q8_0", [3 * W, W], q8([s + f"attn_{p}.weight" for p in "qkv"], [W] * 3, W)
        yield b + "attn_out", "Q8_0", [W, W], q8([s + "attn_out.weight"], [W], W)
        yield b + "ffn_gate_up", "Q8_0", [2 * F, W], q8([s + "ffn_gate.weight", s + "ffn_up.weight"], [F, F], W)
        yield b + "ffn_down", "Q8_0", [W, F], q8([s + "ffn_down.weight"], [W], F)
        yield b + "attn_norm", "F32", [W], f32(s + "ln1.weight")
        yield b + "ffn_norm", "F32", [W], f32(s + "ln2.weight")
    yield "v.pre_proj_norm", "F32", [W], f32("mm.input_norm.weight")
    yield "v.merger", "BF16", [W, W * m * m], g.bf16("mm.patch_merger.weight", [W, W * m * m])
    yield "v.adapter_in", "Q8_0", [n_embd, W], q8(["mm.1.weight"], [n_embd], W)
    yield "v.adapter_out", "Q8_0", [n_embd, n_embd], q8(["mm.2.weight"], [n_embd], n_embd)


def vision_config(params: Path, g: Gguf) -> dict:
    ve = json.loads(params.read_text(encoding="utf-8")).get("vision_encoder") or die(f"{params} has no vision_encoder")
    for ours, theirs in (("num_hidden_layers", "block_count"), ("hidden_size", "embedding_length"),
                         ("intermediate_size", "feed_forward_length"), ("num_attention_heads", "attention.head_count"),
                         ("patch_size", "patch_size"), ("image_size", "image_size"),
                         ("spatial_merge_size", "spatial_merge_size")):
        if int(ve.get(ours, -1)) != int(g.meta(f"clip.vision.{theirs}")):
            die(f"{params}: {ours} is {ve.get(ours)}, the mmproj has {g.meta(f'clip.vision.{theirs}')}")
    for k in ("image_token_id", "image_break_token_id", "image_end_token_id", "rope_theta"):
        if k not in ve:
            die(f"{params}: vision_encoder.{k} is missing")
    return ve


def add_section(pack: Path, name: str, out: Path, meta: dict, undo_dir: str) -> None:
    try:
        append_section(str(pack), name, str(out),
                       json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(name) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; model_file.undo_append restores the file from {undo_dir}")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")


def add_vision(pack: Path, mmproj: Path, params: Path, undo_dir: str) -> None:
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "mistral5":
        die(f"{pack} is not a mistral5 pack")
    if "vision" in m.names() or meta["tensors"].get("vision"):
        die(f"{pack} has an image encoder already")
    g = Gguf(mmproj)
    meta["config"]["vision_encoder"] = vision_config(params, g)
    index = {}
    with tempfile.TemporaryDirectory(dir=pack.parent, prefix=".vision-") as tmp:
        out = Path(tmp) / "vision.bin"
        at = 0
        with open(out, "wb") as f:
            for name, dtype, shape, blob in vision_tensors(g, int(meta["config"]["dim"])):
                pad = -at % 256
                f.write(b"\0" * pad + blob)
                at += pad
                index[name] = {"dtype": dtype, "shape": shape, "offset": at, "bytes": len(blob)}
                at += len(blob)
        meta["tensors"]["vision"] = index
        add_section(pack, "vision", out, meta, undo_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--into", required=True)
    ap.add_argument("--undo-dir", required=True, help="a new folder that keeps the old header and meta")
    a = ap.parse_args(argv)
    pack = Path(a.into)
    for p in (pack, Path(a.mmproj), Path(a.params)):
        if not p.is_file():
            die(f"missing input: {p}")
    add_vision(pack, Path(a.mmproj), Path(a.params), a.undo_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
