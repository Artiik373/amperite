#!/usr/bin/env python3
"""Convert Meta's Muse Glimmer 1.5 30B INT4 GGUFs (uniform Q4_K) into a Q4_U .basalt pack.

    python amperite/sm86/tools/convert/museglimmer_q4u_pack.py \
        --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
        --drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
        --out Muse-Glimmer-1.5-30B-Q4U.basalt

Q4_U (type_id 50) stores uniform Q4_K matrices in 133 bytes per 256 weights:
  xq: [tiles][nu][128] int4   (mma.m16n8k64.s4 fragment layout, nibbles XOR 0x8)
  xd: [tiles][nu][16]  u32    (half2 d, dmin)
  xm: [tiles][nu][16]  u8     (min scale, 0..63)
where tiles = rows // 16 and nu = K // 256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))

from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

TYPE_F32 = 0
TYPE_BF16 = 30
TYPE_Q4U = 50
Q4K_BLOCK = 144


def die(msg: str) -> None:
    raise SystemExit(f"museglimmer_q4u_pack: {msg}")


def q4k_to_q4u(raw: np.ndarray, rows: int, K: int, name: str) -> bytes:
    """Repack uniform Q4_K bytes [rows, K // 256, 144] into Q4_U (133 B/256)."""
    if rows % 16 != 0 or K % 256 != 0:
        die(f"{name}: shape [{rows}, {K}] not a multiple of [16, 256]")
    nu = K // 256
    tiles = rows // 16
    b = np.ascontiguousarray(raw).reshape(rows * nu, Q4K_BLOCK)
    s = b[:, 4:16]
    m = (s[:, 4] & 63).astype(np.uint32)
    v = s.view(np.uint32)
    ok = (
        (v[:, 0] == 0x01010101)
        & (v[:, 1] == 0x01010101 * (((m >> 4) << 6) | m))
        & (v[:, 2] == 0x01010101 * (((m & 15) << 4) | 1))
    )
    if not ok.all():
        bad = int((~ok).sum())
        die(f"{name}: {bad} of {rows * nu} Q4_K blocks are not uniform")

    dm = np.ascontiguousarray(b[:, 0:4]).view(np.uint32).reshape(tiles, 16, nu)
    xd = np.ascontiguousarray(dm.transpose(0, 2, 1))
    xm = np.ascontiguousarray(m.astype(np.uint8).reshape(tiles, 16, nu).transpose(0, 2, 1))
    qs = np.ascontiguousarray(b[:, 16:144]).view(np.uint32).reshape(tiles, 2, 8, nu, 4, 2, 4)
    xq = np.ascontiguousarray(qs.transpose(0, 3, 4, 2, 6, 5, 1)) ^ np.uint32(0x88888888)
    return xq.tobytes() + xd.tobytes() + xm.tobytes()


class GgufSrc:
    def __init__(self, path: Path):
        self.path = path
        self.file = GGUFFile(path)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.tensors = {t.name: t for t in self.file.tensors}

    def raw_bytes(self, name: str, expect_type: str, expect_shape: list[int]) -> np.ndarray:
        t = self.tensors.get(name)
        if t is None:
            die(f"{self.path.name}: missing {name}")
        if t.type_name != expect_type or list(t.shape) != expect_shape:
            die(f"{self.path.name}: {name} is {t.type_name} {t.shape}, expected {expect_type} {expect_shape}")
        n = int(np.prod(expect_shape))
        if expect_type == "F32":
            size = n * 4
        elif expect_type == "BF16":
            size = n * 2
        elif expect_type == "Q4_K":
            size = (n // 256) * Q4K_BLOCK
        else:
            die(f"unsupported type {expect_type}")
        at = self.file.data_start + t.offset
        return self.mm[at : at + size]


def pad_q4k_rows(raw: np.ndarray, rows: int, pad_rows: int, K: int) -> np.ndarray:
    nu = K // 256
    if pad_rows == rows:
        return raw
    extra = np.zeros((pad_rows - rows, nu, Q4K_BLOCK), dtype=np.uint8)
    # uniform scale = 1, d = 0, dmin = 0 -> passes q4u_is_uniform and decodes to 0
    extra[:, :, 4:8] = 1
    extra[:, :, 12:16] = 1
    return np.concatenate([raw.reshape(rows, nu, Q4K_BLOCK), extra], axis=0).reshape(-1)


def unperm_rope_q4k(raw: np.ndarray, n_heads: int, hd: int, K: int) -> np.ndarray:
    """Undo GGUF's interleaved RoPE row permutation (heads, hd/2, 2) -> HF/Basalt NeoX (heads, 2, hd/2)."""
    row_bytes = (K // 256) * Q4K_BLOCK
    return np.ascontiguousarray(raw.reshape(n_heads, hd // 2, 2, row_bytes).transpose(0, 2, 1, 3)).reshape(-1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    ap.add_argument("--drafter", default="", help="dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    ap.add_argument("--vision-from", default="", help="Optional existing MuseGlimmer .basalt pack to copy the v.* vision tower from")
    ap.add_argument("--out", required=True, help="Output .basalt path")
    a = ap.parse_args()

    src = GgufSrc(Path(a.model))
    md = src.file.metadata
    E = int(md["muse-glimmer.embedding_length"])
    F = int(md["muse-glimmer.feed_forward_length"])
    L = int(md["muse-glimmer.block_count"])
    H = int(md["muse-glimmer.attention.head_count"])
    HKV = int(md["muse-glimmer.attention.head_count_kv"])
    HD = int(md["muse-glimmer.attention.key_length"])
    V = int(md["muse-glimmer.vocab_size"])
    V_pad = (V + 127) & ~127
    qd = H * HD
    kd = HKV * HD

    q_scale_arr = src.raw_bytes("blk.0.attn_q_norm.weight", "F32", [HD]).view(np.float32)
    q_scale = float(q_scale_arr[0])

    kv: dict = {
        "general.architecture": "museglimmer",
        "general.name": md.get("general.name", "Muse-Glimmer-1.5-30B-Q4U"),
        "museglimmer.block_count": L,
        "museglimmer.context_length": int(md["muse-glimmer.context_length"]),
        "museglimmer.embedding_length": E,
        "museglimmer.feed_forward_length": F,
        "museglimmer.vocab_size": V,
        "museglimmer.attention.head_count": H,
        "museglimmer.attention.head_count_kv": HKV,
        "museglimmer.attention.key_length": HD,
        "museglimmer.attention.value_length": HD,
        "museglimmer.attention.sliding_window": int(md["muse-glimmer.attention.sliding_window"]),
        "museglimmer.attention.sliding_window_pattern": list(md["muse-glimmer.attention.sliding_window_pattern"]),
        "museglimmer.attention.layer_norm_rms_epsilon": float(md["muse-glimmer.attention.layer_norm_rms_epsilon"]),
        "museglimmer.attention.post_norm_epsilon": 1e-8,
        "museglimmer.attention.q_scale": q_scale,
        "museglimmer.rope.freq_base": float(md["muse-glimmer.rope.freq_base"]),
        "museglimmer.output_multiplier": float(md["muse-glimmer.logit_scale"]),
        "museglimmer.final_logit_softcapping": float(md["muse-glimmer.final_logit_softcapping"]),
        "museglimmer.image_token_id": 200092,
        "museglimmer.weight_format": "q4u",
    }

    tok_blobs: dict[str, bytes] = {}
    for k, val in md.items():
        if k.startswith("tokenizer."):
            if k == "tokenizer.ggml.tokens":
                kv[k] = list(val)
                tok_blobs["tokenizer/vocab.json"] = json.dumps(
                    {tok: i for i, tok in enumerate(val)}, ensure_ascii=False
                ).encode("utf-8")
            elif k == "tokenizer.ggml.merges":
                tok_blobs["tokenizer/merges.txt"] = ("\n".join(val) + "\n").encode("utf-8")
            elif k == "tokenizer.ggml.token_type":
                tok_blobs["tokenizer/token_type.json"] = json.dumps(list(val)).encode("utf-8")
            elif k == "tokenizer.chat_template":
                kv[k] = val
                tok_blobs["tokenizer/chat_template.jinja"] = str(val).encode("utf-8")
            elif k != "tokenizer.ggml.scores":
                kv[k] = val
    # The GGUF names llama.cpp's Inkling pre-type; the pack's adapter and server pre-tokenizer is museglimmer.
    kv["tokenizer.ggml.pre"] = "museglimmer"
    tok_blobs["tokenizer/tokenizer.json"] = json.dumps({"pre": "museglimmer"}).encode("utf-8")

    draft = GgufSrc(Path(a.drafter)) if a.drafter else None
    if draft is not None:
        dmd = draft.file.metadata
        kv.update(
            {
                "museglimmer.dflash.block_count": int(dmd["dflash.block_count"]),
                "museglimmer.dflash.block_size": int(dmd["dflash.block_size"]),
                "museglimmer.dflash.mask_token_id": int(dmd.get("tokenizer.ggml.mask_token_id", 201818)),
                "museglimmer.dflash.target_layers": [int(x) - 1 for x in dmd["dflash.target_layers"]],
                "museglimmer.dflash.conv_kernel": int(dmd.get("dflash.conv_kernel_size", 2)),
                "museglimmer.dflash.conv_group": int(dmd.get("dflash.conv_group_size", 16)),
                "museglimmer.dflash.selector_rank": int(dmd.get("dflash.selector_rank", 256)),
                "museglimmer.dflash.selector_top_k": int(dmd.get("dflash.selector_top_k", 16)),
                "museglimmer.dflash.sliding_window": int(dmd["dflash.attention.sliding_window"]),
                "museglimmer.dflash.attention.head_count": int(dmd["dflash.attention.head_count"]),
                "museglimmer.dflash.attention.head_count_kv": int(dmd["dflash.attention.head_count_kv"]),
                "museglimmer.dflash.attention.key_length": int(dmd["dflash.attention.key_length"]),
                "museglimmer.dflash.feed_forward_length": int(dmd["dflash.feed_forward_length"]),
                "museglimmer.dflash.rope.freq_base": float(dmd["dflash.rope.freq_base"]),
                "museglimmer.dflash.attention.layer_norm_rms_epsilon": float(dmd["dflash.attention.layer_norm_rms_epsilon"]),
            }
        )

    v_src = None
    v_meta = None
    v_sec_off = 0
    v_mm = None
    if a.vision_from:
        vp = Path(a.vision_from)
        v_src = ModelFile(str(vp))
        v_meta = json.loads(v_src.read("meta"))
        v_sec_off = v_src.sections["gguf"][0]
        v_mm = np.memmap(vp, dtype=np.uint8, mode="r")
        for k, val in v_meta["gguf_kv"].items():
            if k.startswith("museglimmer.vision.") or k == "museglimmer.video_token_id":
                kv[k] = val

    out_path = Path(a.out)
    tensors_meta: dict[str, dict] = {}
    off = 0

    def gguf_chunks():
        nonlocal off
        def emit(name: str, type_id: int, shape: list[int], blob: bytes):
            nonlocal off
            pad = (-off) & 255
            if pad:
                off += pad
                yield b"\0" * pad
            tensors_meta[name] = {
                "type_id": type_id,
                "shape": shape,
                "offset": off,
                "bytes": len(blob),
                "section": "gguf",
            }
            off += len(blob)
            yield blob

        print("converting token_embd & output...")
        for tname in ("token_embd", "output"):
            raw = pad_q4k_rows(src.raw_bytes(f"{tname}.weight", "Q4_K", [E, V]), V, V_pad, E)
            yield from emit(f"{tname}.weight", TYPE_Q4U, [E, V_pad], q4k_to_q4u(raw, V_pad, E, tname))
        yield from emit("output_norm.weight", TYPE_F32, [E], src.raw_bytes("output_norm.weight", "F32", [E]).tobytes())

        for l in range(L):
            if l % 8 == 0:
                print(f"converting layer {l}/{L}...")
            b = f"blk.{l}."
            q = unperm_rope_q4k(src.raw_bytes(b + "attn_q.weight", "Q4_K", [E, qd]), H, HD, E)
            g = src.raw_bytes(b + "attn_gate.weight", "Q4_K", [E, qd])
            k = unperm_rope_q4k(src.raw_bytes(b + "attn_k.weight", "Q4_K", [E, kd]), HKV, HD, E)
            v = src.raw_bytes(b + "attn_v.weight", "Q4_K", [E, kd])
            qgkv = np.concatenate([q, g, k, v])
            yield from emit(b + "attn_qgkv.weight", TYPE_Q4U, [E, 2 * qd + 2 * kd], q4k_to_q4u(qgkv, 2 * qd + 2 * kd, E, b + "attn_qgkv"))
            yield from emit(b + "attn_output.weight", TYPE_Q4U, [qd, E], q4k_to_q4u(src.raw_bytes(b + "attn_output.weight", "Q4_K", [qd, E]), E, qd, b + "attn_output"))
            yield from emit(b + "ffn_gate.weight", TYPE_Q4U, [E, F], q4k_to_q4u(src.raw_bytes(b + "ffn_gate.weight", "Q4_K", [E, F]), F, E, b + "ffn_gate"))
            yield from emit(b + "ffn_up.weight", TYPE_Q4U, [E, F], q4k_to_q4u(src.raw_bytes(b + "ffn_up.weight", "Q4_K", [E, F]), F, E, b + "ffn_up"))
            yield from emit(b + "ffn_down.weight", TYPE_Q4U, [F, E], q4k_to_q4u(src.raw_bytes(b + "ffn_down.weight", "Q4_K", [F, E]), E, F, b + "ffn_down"))
            for nname in ("attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"):
                yield from emit(b + nname, TYPE_F32, [E], src.raw_bytes(b + nname, "F32", [E]).tobytes())

        if draft is not None:
            print("converting DFlash2 drafter...")
            dL = kv["museglimmer.dflash.block_count"]
            dF = kv["museglimmer.dflash.feed_forward_length"]
            dqd = kv["museglimmer.dflash.attention.head_count"] * kv["museglimmer.dflash.attention.key_length"]
            dkd = kv["museglimmer.dflash.attention.head_count_kv"] * kv["museglimmer.dflash.attention.key_length"]
            dhd = kv["museglimmer.dflash.attention.key_length"]
            rank = kv["museglimmer.dflash.selector_rank"]
            dyn = 4 * E // kv["museglimmer.dflash.conv_group"]

            fc_raw = draft.raw_bytes("fc.weight", "Q4_K", [5 * E, E]).reshape(E, 5, (E // 256) * Q4K_BLOCK)
            for j in range(5):
                yield from emit(f"dflash.fc.{j}.weight", TYPE_Q4U, [E, E], q4k_to_q4u(fc_raw[:, j, :], E, E, f"dflash.fc.{j}"))
            yield from emit("dflash.hidden_norm.weight", TYPE_F32, [E], draft.raw_bytes("enc.output_norm.weight", "F32", [E]).tobytes())
            yield from emit("dflash.norm.weight", TYPE_F32, [E], draft.raw_bytes("output_norm.weight", "F32", [E]).tobytes())
            yield from emit("dflash.selector.hidden.weight", TYPE_BF16, [E, rank], draft.raw_bytes("selector_hidden.weight", "BF16", [E, rank]).tobytes())
            yield from emit("dflash.selector.pred", TYPE_BF16, [rank, V], draft.raw_bytes("selector_predecessor.weight", "BF16", [rank, V]).tobytes())
            yield from emit("dflash.selector.succ", TYPE_BF16, [rank, V], draft.raw_bytes("selector_successor.weight", "BF16", [rank, V]).tobytes())
            for l in range(dL):
                sb = f"blk.{l}."
                db = f"dflash.blk.{l}."
                yield from emit(db + "attn_q.weight", TYPE_Q4U, [E, dqd], q4k_to_q4u(draft.raw_bytes(sb + "attn_q.weight", "Q4_K", [E, dqd]), dqd, E, db + "attn_q"))
                yield from emit(db + "attn_k.weight", TYPE_Q4U, [E, dkd], q4k_to_q4u(draft.raw_bytes(sb + "attn_k.weight", "Q4_K", [E, dkd]), dkd, E, db + "attn_k"))
                yield from emit(db + "attn_v.weight", TYPE_Q4U, [E, dkd], q4k_to_q4u(draft.raw_bytes(sb + "attn_v.weight", "Q4_K", [E, dkd]), dkd, E, db + "attn_v"))
                yield from emit(db + "attn_output.weight", TYPE_Q4U, [dqd, E], q4k_to_q4u(draft.raw_bytes(sb + "attn_output.weight", "Q4_K", [dqd, E]), E, dqd, db + "attn_output"))
                yield from emit(db + "ffn_gate.weight", TYPE_Q4U, [E, dF], q4k_to_q4u(draft.raw_bytes(sb + "ffn_gate.weight", "Q4_K", [E, dF]), dF, E, db + "ffn_gate"))
                yield from emit(db + "ffn_up.weight", TYPE_Q4U, [E, dF], q4k_to_q4u(draft.raw_bytes(sb + "ffn_up.weight", "Q4_K", [E, dF]), dF, E, db + "ffn_up"))
                yield from emit(db + "ffn_down.weight", TYPE_Q4U, [dF, E], q4k_to_q4u(draft.raw_bytes(sb + "ffn_down.weight", "Q4_K", [dF, E]), E, dF, db + "ffn_down"))
                yield from emit(db + "attn_conv.weight", TYPE_BF16, [E, dyn], draft.raw_bytes(sb + "attn_conv_proj.weight", "BF16", [E, dyn]).tobytes())
                yield from emit(db + "ffn_conv.weight", TYPE_BF16, [E, dyn], draft.raw_bytes(sb + "ffn_conv_proj.weight", "BF16", [E, dyn]).tobytes())
                yield from emit(db + "attn_norm.weight", TYPE_F32, [E], draft.raw_bytes(sb + "attn_norm.weight", "F32", [E]).tobytes())
                yield from emit(db + "post_attention_norm.weight", TYPE_F32, [E], draft.raw_bytes(sb + "ffn_norm.weight", "F32", [E]).tobytes())
                yield from emit(db + "attn_q_norm.weight", TYPE_F32, [dhd], draft.raw_bytes(sb + "attn_q_norm.weight", "F32", [dhd]).tobytes())
                yield from emit(db + "attn_k_norm.weight", TYPE_F32, [dhd], draft.raw_bytes(sb + "attn_k_norm.weight", "F32", [dhd]).tobytes())
                yield from emit(db + "attn_conv.base", TYPE_F32, [4 * E], draft.raw_bytes(sb + "attn_conv_base", "F32", [E, 2, 2]).tobytes())
                yield from emit(db + "ffn_conv.base", TYPE_F32, [4 * E], draft.raw_bytes(sb + "ffn_conv_base", "F32", [E, 2, 2]).tobytes())

        if v_meta is not None:
            print("copying vision tower...")
            for tname, tinfo in v_meta["tensors"].items():
                if not tname.startswith("v."):
                    continue
                at = v_sec_off + int(tinfo["offset"])
                nbytes = int(tinfo["bytes"])
                yield from emit(tname, int(tinfo["type_id"]), list(tinfo["shape"]), bytes(v_mm[at : at + nbytes]))

    w = ModelWriter(str(out_path))
    for sname, sbytes in tok_blobs.items():
        w.add_bytes(sname, sbytes)
    w.add_chunks("gguf", gguf_chunks())
    meta = {
        "arch": "museglimmer",
        "name": kv["general.name"],
        "gguf_kv": kv,
        "tensors": tensors_meta,
    }
    w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    w.close()
    print(f"done: {out_path} ({off / (1 << 30):.2f} GiB weights)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
