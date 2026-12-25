"""Helpers for the native-IQ Mistral 5 GGUF pack layout (raw dense matrices and raw GGUF expert slices)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES

N_EXPERT = 512
LATENT = 768
FFN = 4096
HOUSEHOLDER = 3
HEADS = 24
BLOB_BYTES = FFN * (LATENT // 2) + FFN * (LATENT // 32) + LATENT * (FFN // 2) + LATENT * (FFN // 32)

PRESERVE_DENSE = frozenset({
    "BF16", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
})
GGML_ID_BY_NAME = {name: tid for tid, name in GGML_TYPES.items()}


class PackError(Exception):
    pass


def compact_row_bytes(type_name: str, cols: int) -> int:
    geom = BLOCK_GEOMETRY.get(type_name)
    if geom is None:
        raise PackError(f"dtype {type_name} has no compact block geometry")
    block, size = geom
    if cols % block:
        raise PackError(f"width {cols} is not a multiple of {type_name}'s block {block}")
    return cols // block * size


def native_expert_bytes(up_type: str, down_type: str) -> int:
    return FFN * compact_row_bytes(up_type, LATENT) + LATENT * compact_row_bytes(down_type, FFN)


def update_row_perm(rows: int) -> np.ndarray:
    """Row indices of llama.cpp's `_reorder_updates` to release order: (head, update, row)."""
    if rows % (HOUSEHOLDER * HEADS):
        raise PackError(f"update matrix has {rows} rows, not whole (head, update) groups")
    return np.arange(rows).reshape(HOUSEHOLDER, HEADS, -1).swapaxes(0, 1).reshape(-1)


def planar_to_ggml_mxfp4(planar: bytes, rows: int, cols: int) -> bytes:
    """Lossless planar [even/odd codes][E8M0 scales] -> GGML MXFP4 rows (type 39)."""
    qbytes = rows * (cols // 2)
    sbytes = rows * (cols // 32)
    if len(planar) != qbytes + sbytes:
        raise PackError(f"planar MXFP4 is {len(planar)} bytes, expected {qbytes + sbytes}")
    blob = np.frombuffer(planar, dtype=np.uint8)
    qs = blob[:qbytes].reshape(rows, cols // 2)
    sc = blob[qbytes:].reshape(rows, cols // 32)
    codes = np.empty((rows, cols), dtype=np.uint8)
    codes[:, 0::2] = qs & 0x0F
    codes[:, 1::2] = qs >> 4
    codes = codes.reshape(rows, cols // 32, 32)
    out = np.empty((rows, cols // 32, 17), dtype=np.uint8)
    out[..., 0] = sc
    out[..., 1:] = codes[..., :16] | (codes[..., 16:] << 4)
    return out.tobytes()


def native_expert_plan(g, esrcs: list[tuple[str, str, str]]) -> tuple[list[int], list[int], list[int], int]:
    """Per-block blob sizes and (up, down) GGML type ids of the raw GGUF expert slices."""
    allowed = PRESERVE_DENSE - {"BF16"}
    block_bytes, up_types, down_types = [], [], []
    total = 0
    for label, up_name, dn_name in esrcs:
        tu, td = g.t.get(up_name), g.t.get(dn_name)
        if tu is None or td is None:
            raise PackError(f"{label}: expert tensor missing")
        for t, ne in ((tu, [LATENT, FFN, N_EXPERT]), (td, [FFN, LATENT, N_EXPERT])):
            if [d for d in t.shape if d != 1] != ne:
                raise PackError(f"{t.name}: shape {t.shape}, expected {ne}")
            if t.type_name not in allowed:
                raise PackError(f"{t.name}: {t.type_name} cannot be stored as a native expert")
        nb = native_expert_bytes(tu.type_name, td.type_name)
        block_bytes.append(nb)
        up_types.append(int(GGML_ID_BY_NAME[tu.type_name]))
        down_types.append(int(GGML_ID_BY_NAME[td.type_name]))
        total += nb * N_EXPERT
    return block_bytes, up_types, down_types, total


def native_layout_text(labels: list[str], block_bytes: list[int], up_types: list[int], down_types: list[int]) -> bytes:
    total = sum(b * N_EXPERT for b in block_bytes)
    head = (f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {N_EXPERT}, total {total}; "
            f"native IQ raw GGUF slices, blob [up | down], no gate)\n")
    lines = []
    off = 0
    for lab, nb, ut, dt in zip(labels, block_bytes, up_types, down_types):
        lines.append(f"{lab} {ut} {dt} {off} {nb} {ut}\n")
        off += nb * N_EXPERT
    return (head + "".join(lines)).encode()


def native_attach_info(old_path: Path, params: dict, labels: list[str]):
    from model_file import ModelFile  # noqa: E402
    old = ModelFile(str(old_path))
    try:
        old_meta = json.loads(old.read("meta"))
    except (KeyError, ValueError) as exc:
        raise PackError(f"{old_path}: not a readable basalt pack") from exc
    if old_meta.get("arch") != "mistral5":
        raise PackError(f"{old_path}: not a mistral5 pack")
    if json.loads(old.read("params.json")) != params:
        raise PackError(f"{old_path}: params.json differs from the converted GGUF")
    if {k: v for k, v in old_meta.get("config", {}).items() if k != "vision_encoder"} != params:
        raise PackError(f"{old_path}: meta.config differs from the converted GGUF")
    blocks = (old_meta.get("experts") or {}).get("blocks") or []
    if blocks[:-1] != labels or len(blocks) != len(labels) + 1 or blocks[-1] != "mtp0":
        raise PackError(f"{old_path}: expert blocks do not line up with this GGUF")
    if (old_meta.get("experts") or {}).get("blob_bytes") != BLOB_BYTES:
        raise PackError(f"{old_path}: expert blob bytes are not {BLOB_BYTES}")
    for sec in ("mtp", "vision", "experts"):
        if sec not in old.sections:
            raise PackError(f"{old_path}: missing section {sec}")
    for group in ("mtp", "vision"):
        if not (old_meta.get("tensors") or {}).get(group):
            raise PackError(f"{old_path}: missing meta.tensors.{group}")
    if "vision_encoder" not in old_meta.get("config", {}):
        raise PackError(f"{old_path}: meta.config has no vision_encoder")
    return old, old_meta


def native_expert_stream(g, esrcs: list[tuple[str, str, str]], mtp_source=None):
    """Yield the raw [up | down] GGUF slices of each expert, block by block."""
    for label, up_name, dn_name in esrcs:
        tu, td = g.t[up_name], g.t[dn_name]
        up_row = compact_row_bytes(tu.type_name, LATENT)
        dn_row = compact_row_bytes(td.type_name, FFN)
        up_slice = FFN * up_row
        dn_slice = LATENT * dn_row
        raw_u = g.raw(tu)
        raw_d = g.raw(td)
        if raw_u.size != N_EXPERT * up_slice or raw_d.size != N_EXPERT * dn_slice:
            raise PackError(f"{label}: expert tensor bytes do not match the block geometry")
        print(f"  experts block {label}: {tu.type_name}/{td.type_name} {up_slice + dn_slice} B x {N_EXPERT}", flush=True)
        for e in range(N_EXPERT):
            yield bytes(raw_u[e * up_slice:(e + 1) * up_slice])
            yield bytes(raw_d[e * dn_slice:(e + 1) * dn_slice])
    if mtp_source is not None:
        old, labels = mtp_source
        path, off, size = old.at("experts")
        mtp_off = off + len(labels) * N_EXPERT * BLOB_BYTES
        need = N_EXPERT * BLOB_BYTES
        if mtp_off + need > off + size:
            raise PackError(f"{path}: old pack's mtp0 expert block is truncated")
        s1 = FFN * (LATENT // 2) + FFN * (LATENT // 32)
        s2 = LATENT * (FFN // 2) + LATENT * (FFN // 32)
        if s1 + s2 != BLOB_BYTES:
            raise PackError("planar MXFP4 blob parts do not sum to the blob size")
        print(f"  experts block mtp0: repacking {N_EXPERT} planar MXFP4 blobs to GGML MXFP4", flush=True)
        with open(path, "rb") as f:
            f.seek(mtp_off)
            for e in range(N_EXPERT):
                planar = f.read(BLOB_BYTES)
                if len(planar) != BLOB_BYTES:
                    raise PackError(f"{path}: short read of old mtp0 expert {e}")
                up = planar_to_ggml_mxfp4(planar[:s1], FFN, LATENT)
                dn = planar_to_ggml_mxfp4(planar[s1:], LATENT, FFN)
                if len(up) != FFN * (LATENT // 32) * 17 or len(dn) != LATENT * (FFN // 32) * 17:
                    raise PackError("repacked MXFP4 MTP expert has the wrong size")
                yield up
                yield dn
