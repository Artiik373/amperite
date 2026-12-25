#!/usr/bin/env python3
"""Build the .basalt pack of Mistral 5 Nano from a `nemochonk` or `mistral5` GGUF.

    python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src X.gguf --out models/Mistral5-Nano-gguf.basalt [--dry-run] [--jobs N]

Supports two GGUF layouts:
  nemochonk   llama.cpp K-quant/IQ build: default dequantises dense matrices to BF16, requantises experts to MXFP4,
              inverts stored wide-residual and A_log transforms, and restores (head, update) row order; --native-iq
              keeps dense and expert GGUF slices raw (with optional --attach-from for vision/MTP) for the native-IQ
              engine loader.
  mistral5    native MXFP4 + Q8_0 build (with optional MTP drafter): carries Q8_0 matrices losslessly,
              repacks GGML MXFP4 experts losslessly to planar MXFP4, carries BF16-exact F32 norms/logits/gates
              directly, and writes the MTP section and mtp0 experts when present.

Sections: meta, params.json, tokenizer/*, experts, experts.layout, trunk, [mtp] (see amperite/docs/mistral5).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))

import ggufq  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, GGUFFile, TensorInfo  # noqa: E402
from mistral5_tokenizer import tokenizer_files  # noqa: E402
from mistral5_native_iq import (PRESERVE_DENSE, PackError, native_attach_info, native_expert_plan,  # noqa: E402
                              native_expert_stream, native_layout_text, planar_to_ggml_mxfp4, update_row_perm)

ARCH = "mistral5"
N_EXPERT = 512
LATENT = 768
FFN = 4096
HIDDEN = 3072
STREAMS = 3
HEADS = 24
HOUSEHOLDER = 3
MAX_FORGET = 0.1
ROW_CHUNK = 8192
EXPERT_PART_ROWS = ((FFN, LATENT), (LATENT, FFN))   # w1 [4096][768], w2 [768][4096]
BLOB_BYTES = sum(r * c // 2 + r * c // 32 for r, c in EXPERT_PART_ROWS)
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
E2M1_MID = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
# the nearest E2M1 code of a value in quarter steps: every midpoint is a multiple of 0.25, so a bin never straddles one
_E2M1_BIN = np.searchsorted(E2M1_MID, (np.arange(25) + 0.5) / 4).astype(np.uint8)



# ----------------------------------------------------------------------------------------------------------- numerics

def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 to BF16 bits (uint16), round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def is_bf16_exact(x: np.ndarray) -> bool:
    return bool((np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) & 0xFFFF == 0).all())


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-30, 1 - 1e-12)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x.astype(np.float64)))


def reorder_updates(w: np.ndarray, to_release: bool) -> np.ndarray:
    """llama.cpp's `_reorder_updates` (head, update, rows) -> (update, head, rows) and its inverse, on the first axis."""
    if to_release:
        return w.reshape(HOUSEHOLDER, HEADS, -1, *w.shape[1:]).swapaxes(0, 1).reshape(w.shape)
    return w.reshape(HEADS, HOUSEHOLDER, -1, *w.shape[1:]).swapaxes(0, 1).reshape(w.shape)


def mxfp4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x [rows][n] float32, n a multiple of 32 -> (codes [rows][n / 2] u8, E8M0 scales [rows][n / 32] u8).
    Two E2M1 values a byte, the even element in the low nibble. The scale is the better of two candidates by squared error."""
    rows, n = x.shape
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    a = np.abs(b)
    amax = a.max(axis=1)
    e0 = np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2
    best_err = best_e = best_idx = None
    for d in (0, 1):
        e = np.clip(e0 + d, -126, 127)
        y = a * np.exp2(-e).astype(np.float32)[:, None]                       # exact: a power-of-two scale
        idx = _E2M1_BIN[np.minimum(y * 4, 24).astype(np.uint8)]
        err = ((E2M1[idx] - y) ** 2).sum(axis=1) * np.exp2(2 * e)
        if best_err is None:
            best_err, best_e, best_idx = err, e, idx
        else:
            take = err < best_err
            best_err = np.where(take, err, best_err)
            best_e = np.where(take, e, best_e)
            best_idx = np.where(take[:, None], idx, best_idx)
    code = best_idx | ((b < 0).astype(np.uint8) << 3)
    qs = (code[:, 0::2] | (code[:, 1::2] << 4)).reshape(rows, n // 2)
    sc = (best_e + 127).astype(np.uint8).reshape(rows, n // 32)
    return qs, sc


def ggml_mxfp4_to_planar(raw: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Lossless repack from GGML MXFP4 (17B/32: [e, q0..q15] split-half nibbles) to planar [qs, sc] even/odd nibbles."""
    blk = raw.reshape(rows, cols // 32, 17)
    sc = np.ascontiguousarray(blk[:, :, 0])
    q = blk[:, :, 1:]
    lo = q & 0x0F
    hi = q >> 4
    qs = np.empty((rows, cols // 32, 16), dtype=np.uint8)
    qs[:, :, 0:8] = lo[:, :, 0::2] | (lo[:, :, 1::2] << 4)
    qs[:, :, 8:16] = hi[:, :, 0::2] | (hi[:, :, 1::2] << 4)
    return qs.reshape(rows, cols // 2), sc


def mxfp4_decode(qs: np.ndarray, sc: np.ndarray) -> np.ndarray:
    rows = qs.shape[0]
    lo, hi = qs & 0xF, qs >> 4
    code = np.empty((rows, qs.shape[1] * 2), dtype=np.uint8)
    code[:, 0::2], code[:, 1::2] = lo, hi
    val = E2M1[code & 7] * np.where(code & 8, -1.0, 1.0).astype(np.float32)
    scale = np.exp2(sc.astype(np.float32) - 127)
    return (val.reshape(rows, -1, 32) * scale[:, :, None]).reshape(rows, -1)


# ----------------------------------------------------------------------------------------------------------- GGUF access

class Gguf:
    def __init__(self, path: Path):
        self.path = path
        self.f = GGUFFile(path)
        self.t = {t.name: t for t in self.f.tensors}
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def meta(self, key, default=None):
        return self.f.metadata.get(key, default)

    @staticmethod
    def shape(t: TensorInfo) -> list[int]:
        """numpy shape: GGUF dimensions reversed, trailing ones dropped."""
        ne = list(t.shape)
        while len(ne) > 1 and ne[-1] == 1:
            ne.pop()
        return ne[::-1]

    def raw(self, t: TensorInfo) -> np.ndarray:
        n = t.expected_bytes()
        if n is None:
            raise PackError(f"{t.name}: type {t.type_name} has no byte geometry")
        o = self.f.data_start + t.offset
        return self.mm[o:o + n]

    def rows(self, t: TensorInfo, lo: int, hi: int) -> np.ndarray:
        """Rows [lo, hi) of the tensor viewed as [rows][last axis] as float32."""
        shape = self.shape(t)
        width = shape[-1]
        raw = self.raw(t)
        if t.type_name in ("F32", "F16"):
            dt = np.float32 if t.type_name == "F32" else np.float16
            return np.asarray(raw.view(dt).reshape(-1, width)[lo:hi], dtype=np.float32)
        block, size = ggufq.GGML_QUANT_SIZES[ggufq.GGMLQuantizationType[t.type_name]]
        row_bytes = width // block * size
        return ggufq.dequantize(np.asarray(raw.reshape(-1, row_bytes)[lo:hi]), ggufq.GGMLQuantizationType[t.type_name]).reshape(hi - lo, width)

    def full(self, t: TensorInfo) -> np.ndarray:
        shape = self.shape(t)
        n_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        return self.rows(t, 0, n_rows).reshape(shape)


# ----------------------------------------------------------------------------------------------------------- geometry

def is_native_mistral5(g: Gguf) -> bool:
    return g.meta("general.architecture") == "mistral5"


def block_plan(g: Gguf) -> list[dict]:
    """The blocks of the file with the release's sublayer numbers: a mixer, then a dense or MoE feed-forward when the block has one."""
    if is_native_mistral5(g):
        pat = g.meta("mistral5.hybrid_layer_pattern")
        if not isinstance(pat, str) or not pat:
            raise PackError("mistral5.hybrid_layer_pattern is missing")
        out: list[dict] = []
        blk_idx = 0
        for sub, c in enumerate(pat):
            if c in "M*":
                out.append({"b": blk_idx, "mixer": c, "mixer_layer": sub, "ffn": None, "ffn_layer": None, "ffn_b": None})
                blk_idx += 1
            elif c == "-":
                if not out or out[-1]["ffn"] is not None:
                    raise PackError(f"unexpected dense FFN '-' at sublayer {sub}")
                out[-1]["ffn"] = "-"
                out[-1]["ffn_layer"] = sub
                out[-1]["ffn_b"] = blk_idx
                blk_idx += 1
            elif c == "E":
                if not out or out[-1]["ffn"] is not None:
                    raise PackError(f"unexpected MoE 'E' at sublayer {sub}")
                out[-1]["ffn"] = "E"
                out[-1]["ffn_layer"] = sub
                out[-1]["ffn_b"] = out[-1]["b"]
            else:
                raise PackError(f"unexpected layer character {c!r} at sublayer {sub}")
        if blk_idx != int(g.meta("mistral5.block_count")):
            raise PackError(f"hybrid_layer_pattern yields {blk_idx} blocks, mistral5.block_count is {g.meta('mistral5.block_count')}")
        return out

    n = int(g.meta("nemochonk.block_count"))
    kv = g.meta("nemochonk.attention.head_count_kv")
    ff = g.meta("nemochonk.feed_forward_length")
    fe = g.meta("nemochonk.expert_feed_forward_length")
    if not (len(kv) == len(ff) == len(fe) == n):
        raise PackError("per-block metadata arrays do not match block_count")
    out, sub = [], 0
    for b in range(n):
        blk = {"b": b, "mixer": "*" if kv[b] else "M", "mixer_layer": sub, "ffn": None, "ffn_layer": None, "ffn_b": b}
        sub += 1
        if ff[b] and fe[b]:
            raise PackError(f"block {b} has a dense and an expert feed-forward")
        if ff[b] or fe[b]:
            blk["ffn"], blk["ffn_layer"] = ("-" if ff[b] else "E"), sub
            sub += 1
        out.append(blk)
    return out


def pattern_of(plan: list[dict]) -> str:
    return "".join(b["mixer"] + (b["ffn"] or "") for b in plan)


def check_metadata(g: Gguf) -> None:
    if is_native_mistral5(g):
        want = {
            "general.architecture": "mistral5",
            "mistral5.embedding_length": HIDDEN,
            "mistral5.feed_forward_length": 12288,
            "mistral5.attention.head_count": 16,
            "mistral5.attention.head_count_kv": 1,
            "mistral5.attention.key_length": 256,
            "mistral5.attention.value_length": 256,
            "mistral5.expert_count": N_EXPERT,
            "mistral5.expert_used_count": 10,
            "mistral5.expert_shared_count": 1,
            "mistral5.expert_latent_dim": LATENT,
            "mistral5.expert_feed_forward_length": FFN,
            "mistral5.dsa.head_count": 4,
            "mistral5.dsa.head_dim": 128,
            "mistral5.dsa.top_k": 2048,
            "mistral5.gdp.conv_kernel": 4,
            "mistral5.gdp.qk_head_count": HEADS,
            "mistral5.gdp.v_head_count": HEADS,
            "mistral5.gdp.qk_head_dim": 128,
            "mistral5.gdp.v_head_dim": 64,
            "mistral5.gdp.num_householder": HOUSEHOLDER,
            "mistral5.wide_residual.count": STREAMS,
            "mistral5.router_bias_space": "score",
        }
        bad = [f"{k}: {g.meta(k)!r} (expected {v!r})" for k, v in want.items() if g.meta(k) != v]
        lb = g.meta("mistral5.gdp.decay_lower_bound")
        if lb is not None and abs(float(lb)) > 1e-9:
            bad.append(f"mistral5.gdp.decay_lower_bound={lb}; the engine runs no decay lower bound")
        mtp = g.meta("mistral5.nextn_predict_layers")
        if mtp not in (None, 0, 1):
            bad.append(f"mistral5.nextn_predict_layers={mtp} (expected 0 or 1)")
        if len(g.meta("tokenizer.ggml.tokens") or []) != 262144:
            bad.append("vocab_size is not 262144")
        if bad:
            raise PackError("the GGUF is not Mistral 5 Nano's: " + "; ".join(bad))
        return

    want = {"general.architecture": "nemochonk", "nemochonk.embedding_length": HIDDEN, "nemochonk.attention.head_count": 16,
            "nemochonk.attention.key_length": 256, "nemochonk.attention.value_length": 256, "nemochonk.expert_count": N_EXPERT,
            "nemochonk.expert_used_count": 10, "nemochonk.expert_shared_count": 1, "nemochonk.moe_latent_size": LATENT,
            "nemochonk.attention.indexer.head_count": 4, "nemochonk.attention.indexer.key_length": 128,
            "nemochonk.attention.indexer.top_k": 2048, "nemochonk.ssm.conv_kernel": 4, "nemochonk.ssm.group_count": HEADS,
            "nemochonk.ssm.state_size": 128, "nemochonk.ssm.time_step_rank": HEADS, "nemochonk.ssm.inner_size": 1536,
            "nemochonk.hyper_connection.count": STREAMS, "nemochonk.vocab_size": 262144, "nemochonk.expert_gating_func": 2,
            "nemochonk.expert_weights_norm": True, "nemochonk.router_bias_space": "score"}
    bad = [f"{k}: {g.meta(k)!r} (expected {v!r})" for k, v in want.items() if g.meta(k) != v]
    if g.meta("nemochonk.ssm.decay_min") is not None:
        bad.append("nemochonk.ssm.decay_min is set; the engine runs no decay lower bound")
    if g.meta("nemochonk.nextn_predict_layers"):
        bad.append("the GGUF has an MTP block; this converter writes no MTP section")
    if bad:
        raise PackError("the GGUF is not Mistral 5 Nano's: " + "; ".join(bad))


def vocab_size_of(g: Gguf) -> int:
    if is_native_mistral5(g):
        return len(g.meta("tokenizer.ggml.tokens"))
    return int(g.meta("nemochonk.vocab_size"))


def has_mtp_of(g: Gguf) -> bool:
    return is_native_mistral5(g) and int(g.meta("mistral5.nextn_predict_layers") or 0) == 1


def params_json(g: Gguf, pattern: str) -> dict:
    """The release's params.json keys the engine and the converter read, from the GGUF's metadata."""
    m = g.meta
    if is_native_mistral5(g):
        return {"dim": HIDDEN, "n_layers": len(pattern), "head_dim": m("mistral5.attention.key_length"), "hidden_dim": 12288,
                "n_heads": m("mistral5.attention.head_count"), "n_kv_heads": 1, "vocab_size": vocab_size_of(g),
                "tied_embeddings": False, "hybrid_layer_pattern": pattern,
                "moe": {"num_experts": N_EXPERT, "num_experts_per_tok": m("mistral5.expert_used_count"),
                        "expert_hidden_dim": FFN, "expert_latent_dim": LATENT, "num_shared_experts": 1,
                        "routed_scale": round(float(m("mistral5.expert_weight_scale")), 6), "renorm_strategy": "NORMALIZED_SIGMOID",
                        "router_bias_space": m("mistral5.router_bias_space")},
                "gdp": {"num_householder": HOUSEHOLDER, "n_qk_heads": HEADS, "n_v_heads": HEADS, "qk_head_dim": 128, "v_head_dim": 64,
                        "conv_kernel_size": 4},
                "dsa": {"n_heads": 4, "head_dim": 128, "topk": m("mistral5.dsa.top_k"), "norm_eps": 1e-6},
                "residual": {"wide_residual": {"num_residuals": STREAMS, "retention": {"max_forget": MAX_FORGET}}},
                "squared_relu_tanh_clamp_scale": int(round(float(m("mistral5.squared_relu_tanh_clamp_scale") or 16)))}

    return {"dim": HIDDEN, "n_layers": len(pattern), "head_dim": m("nemochonk.attention.key_length"), "hidden_dim": 12288,
            "n_heads": m("nemochonk.attention.head_count"), "n_kv_heads": 1, "vocab_size": m("nemochonk.vocab_size"),
            "tied_embeddings": False, "hybrid_layer_pattern": pattern,
            "moe": {"num_experts": N_EXPERT, "num_experts_per_tok": m("nemochonk.expert_used_count"),
                    "expert_hidden_dim": FFN, "expert_latent_dim": LATENT, "num_shared_experts": 1,
                    "routed_scale": round(float(m("nemochonk.expert_weights_scale")), 6), "renorm_strategy": "NORMALIZED_SIGMOID",
                    "router_bias_space": m("nemochonk.router_bias_space")},
            "gdp": {"num_householder": HOUSEHOLDER, "n_qk_heads": HEADS, "n_v_heads": HEADS, "qk_head_dim": 128, "v_head_dim": 64,
                    "conv_kernel_size": 4},
            "dsa": {"n_heads": 4, "head_dim": 128, "topk": m("nemochonk.attention.indexer.top_k"), "norm_eps": 1e-6},
            "residual": {"wide_residual": {"num_residuals": STREAMS, "retention": {"max_forget": MAX_FORGET}}},
            "squared_relu_tanh_clamp_scale": 16}


# ----------------------------------------------------------------------------------------------------------- tensor plan

class Out:
    """One tensor of trunk or mtp: its release name, dtype (BF16/F32/Q8_0), shape, and byte-chunk generator."""

    def __init__(self, name, dtype, shape, make, nbytes=None):
        self.name, self.dtype, self.shape, self.make = name, dtype, list(shape), make
        if nbytes is not None:
            self._nbytes = int(nbytes)
        elif dtype == "Q8_0":
            rows, cols = int(np.prod(self.shape[:-1])), self.shape[-1]
            self._nbytes = rows * (cols // 32) * 34
        else:
            self._nbytes = int(np.prod(self.shape)) * (4 if dtype == "F32" else 2)

    @property
    def nbytes(self) -> int:
        return self._nbytes


def _plan_native_mistral5(g: Gguf, plan: list[dict], consumed: set[str]) -> tuple[list[Out], list[Out]]:
    trunk: list[Out] = []
    mtp: list[Out] = []

    def get(name: str) -> TensorInfo:
        if name not in g.t:
            raise PackError(f"the GGUF has no tensor {name}")
        consumed.add(name)
        return g.t[name]

    def dense(dst_list: list[Out], dst: str, src: str):
        t = get(src)
        shape = Gguf.shape(t)
        if t.type_name == "Q8_0":
            raw = g.raw(t)
            n = shape[0]
            row_bytes = (shape[-1] // 32) * 34

            def make(raw=raw, n=n, row_bytes=row_bytes):
                for lo in range(0, n, ROW_CHUNK):
                    hi = min(n, lo + ROW_CHUNK)
                    yield bytes(raw[lo * row_bytes:hi * row_bytes])

            dst_list.append(Out(dst, "Q8_0", shape, make, nbytes=n * row_bytes))
        else:
            def make(t=t, shape=shape):
                n = shape[0]
                for lo in range(0, n, ROW_CHUNK):
                    yield to_bf16(g.rows(t, lo, min(n, lo + ROW_CHUNK))).tobytes()

            dst_list.append(Out(dst, "BF16", shape, make))

    def vector(dst_list: list[Out], dst: str, src: str, dtype="BF16", shape=None):
        t = get(src)
        sh = shape or Gguf.shape(t)

        def make(t=t, dtype=dtype):
            x = g.full(t)
            if dtype == "F32":
                yield np.ascontiguousarray(x, dtype=np.float32).tobytes()
                return
            if not is_bf16_exact(x):
                raise PackError(f"{t.name}: values are not BF16 exact")
            yield to_bf16(x).tobytes()

        dst_list.append(Out(dst, dtype, sh, make))

    dense(trunk, "tok_embeddings.weight", "token_embd.weight")
    dense(trunk, "output.weight", "output.weight")
    vector(trunk, "norm.weight", "output_norm.weight")
    vector(trunk, "wide_residual_readout.read_logit", "output_wide_read.weight")

    for b in plan:
        i = b["b"]
        a = f"layers.{b['mixer_layer']}."
        f = f"layers.{b['ffn_layer']}." if b["ffn_layer"] is not None else None
        s = f"blk.{i}."
        vector(trunk, a + "attention_norm.weight", s + "attn_norm.weight")
        vector(trunk, a + "attention_connection.reader.read_logit", s + "attn_read.weight")
        vector(trunk, a + "attention_connection.writer.write_logit", s + "attn_write.weight")
        vector(trunk, a + "attention_connection.writer.discount.retention_logit", s + "attn_retain.weight")
        at = a + "attention."
        if b["mixer"] == "M":
            dense(trunk, at + "wq.weight", s + "gdp_q.weight")
            dense(trunk, at + "wk.weight", s + "gdp_k.weight")
            dense(trunk, at + "wv.weight", s + "gdp_v.weight")
            dense(trunk, at + "wo_gate.weight", s + "gdp_gate.weight")
            dense(trunk, at + "wo.weight", s + "gdp_out.weight")
            dense(trunk, at + "w_decay.weight", s + "gdp_decay.weight")
            dense(trunk, at + "w_beta.weight", s + "gdp_beta.weight")
            vector(trunk, at + "decay.A_log", s + "gdp_a_log.weight")
            vector(trunk, at + "decay.dt_bias", s + "gdp_dt_bias.weight")
            vector(trunk, at + "o_norm.weight", s + "gdp_o_norm.weight")
            vector(trunk, at + "q_conv1d.weight", s + "gdp_q_conv.weight")
            vector(trunk, at + "k_conv1d.weight", s + "gdp_k_conv.weight")
            vector(trunk, at + "v_conv1d.weight", s + "gdp_v_conv.weight")
        else:
            for dst, src in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output")):
                dense(trunk, f"{at}{dst}.weight", f"{s}{src}.weight")
            ix = at + "indexer."
            dense(trunk, ix + "wq_b.weight", s + "idx_wq_b.weight")
            dense(trunk, ix + "wk.weight", s + "idx_wk.weight")
            dense(trunk, ix + "weights_proj.weight", s + "idx_weights.weight")
            vector(trunk, ix + "q_input_norm.weight", s + "idx_q_norm.weight")
            vector(trunk, ix + "q_input_norm.bias", s + "idx_q_norm.bias")
            vector(trunk, ix + "k_norm.weight", s + "idx_k_norm.weight")
            vector(trunk, ix + "k_norm.bias", s + "idx_k_norm.bias")
        if b["ffn"] is None:
            continue
        sf = f"blk.{b['ffn_b']}."
        owner = f if b["ffn"] == "-" else a
        vector(trunk, owner + "ffn_norm.weight", sf + "ffn_norm.weight")
        vector(trunk, owner + "ffn_connection.reader.read_logit", sf + "ffn_read.weight")
        vector(trunk, owner + "ffn_connection.writer.write_logit", sf + "ffn_write.weight")
        vector(trunk, owner + "ffn_connection.writer.discount.retention_logit", sf + "ffn_retain.weight")
        if b["ffn"] == "-":
            dense(trunk, f + "ffn.ffn.w1.weight", sf + "ffn_up.weight")
            dense(trunk, f + "ffn.ffn.w2.weight", sf + "ffn_down.weight")
        else:
            vector(trunk, a + "gate.weight", sf + "ffn_gate_inp.weight")
            vector(trunk, a + "router_biases", sf + "ffn_exp_probs_b", dtype="F32")
            dense(trunk, a + "routed_expert_down_proj.weight", sf + "moe_down_proj.weight")
            dense(trunk, a + "routed_expert_up_proj.weight", sf + "moe_up_proj.weight")
            vector(trunk, a + "routed_expert_norm.weight", sf + "moe_up_norm.weight")
            dense(trunk, a + "shared_experts.w1.weight", sf + "ffn_up_shexp.weight")
            dense(trunk, a + "shared_experts.w2.weight", sf + "ffn_down_shexp.weight")
            vector(trunk, a + "shortcut_moe_reader.read_logit", sf + "moe_sc_read.weight")
            vector(trunk, a + "shortcut_moe_pre_norm.weight", sf + "moe_sc_norm.weight")

    if has_mtp_of(g):
        a = "mtp_layers.0."
        at = a + "attention."
        ix = at + "indexer."
        dense(mtp, "mtp_linear.weight", "mtp.eh_proj.weight")
        vector(mtp, "mtp_norm.weight", "mtp.shared_head_norm.weight")
        vector(mtp, "mtp_norm_e.weight", "mtp.enorm.weight")
        vector(mtp, "mtp_norm_h.weight", "mtp.hnorm.weight")
        vector(mtp, a + "attention_norm.weight", "mtp.attn_norm.weight")
        for dst, src in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output")):
            dense(mtp, f"{at}{dst}.weight", f"mtp.{src}.weight")
        dense(mtp, ix + "wq_b.weight", "mtp.idx_wq_b.weight")
        dense(mtp, ix + "wk.weight", "mtp.idx_wk.weight")
        dense(mtp, ix + "weights_proj.weight", "mtp.idx_weights.weight")
        vector(mtp, ix + "q_input_norm.weight", "mtp.idx_q_norm.weight")
        vector(mtp, ix + "q_input_norm.bias", "mtp.idx_q_norm.bias")
        vector(mtp, ix + "k_norm.weight", "mtp.idx_k_norm.weight")
        vector(mtp, ix + "k_norm.bias", "mtp.idx_k_norm.bias")
        vector(mtp, a + "ffn_norm.weight", "mtp.ffn_norm.weight")
        vector(mtp, a + "shortcut_moe_pre_norm.weight", "mtp.moe_sc_norm.weight")
        vector(mtp, a + "gate.weight", "mtp.ffn_gate_inp.weight")
        vector(mtp, a + "router_biases", "mtp.ffn_exp_probs_b", dtype="F32")
        dense(mtp, a + "routed_expert_down_proj.weight", "mtp.moe_down_proj.weight")
        vector(mtp, a + "routed_expert_norm.weight", "mtp.moe_up_norm.weight")
        dense(mtp, a + "routed_expert_up_proj.weight", "mtp.moe_up_proj.weight")
        dense(mtp, a + "shared_experts.w1.weight", "mtp.ffn_up_shexp.weight")
        dense(mtp, a + "shared_experts.w2.weight", "mtp.ffn_down_shexp.weight")

    return trunk, mtp


def plan_trunk(g: Gguf, plan: list[dict], consumed: set[str], native_iq: bool = False) -> tuple[list[Out], list[Out]]:
    if is_native_mistral5(g):
        return _plan_native_mistral5(g, plan, consumed)

    outs: list[Out] = []

    def get(name: str) -> TensorInfo:
        if name not in g.t:
            raise PackError(f"the GGUF has no tensor {name}")
        consumed.add(name)
        return g.t[name]

    def dense(dst: str, src: str, fn=None, reorder: bool = False):
        """A matrix as BF16 (or its raw quantized rows with native_iq): dequantised rows, in chunks; `fn` reorders the whole tensor."""
        t = get(src)
        shape = Gguf.shape(t)
        if native_iq and fn is None and t.type_name in PRESERVE_DENSE:
            raw = g.raw(t)
            row_bytes = raw.size // shape[0]
            if row_bytes * shape[0] != raw.size:
                raise PackError(f"{t.name}: raw size {raw.size} is not {shape[0]} rows")
            if reorder:
                rows = shape[0]
                perm = update_row_perm(rows)
                def make(raw=raw, rows=rows, row_bytes=row_bytes, perm=perm):
                    arr = np.asarray(raw).reshape(rows, row_bytes)[perm]
                    yield np.ascontiguousarray(arr).tobytes()
            else:
                def make(raw=raw):
                    chunk = 64 << 20
                    for off in range(0, raw.size, chunk):
                        yield bytes(raw[off:off + chunk])
            outs.append(Out(dst, t.type_name, shape, make, nbytes=raw.size))
            return
        if fn is None or reorder:
            perm = update_row_perm(shape[0]) if (reorder and fn is None) else None
            def make(t=t, shape=shape, fn=fn, perm=perm):
                n = shape[0]
                if perm is not None:
                    rows = g.rows(t, 0, n)
                    yield to_bf16(rows[perm]).tobytes()
                    return
                for lo in range(0, n, ROW_CHUNK):
                    yield to_bf16(g.rows(t, lo, min(n, lo + ROW_CHUNK))).tobytes()
        else:
            def make(t=t, fn=fn):
                yield to_bf16(fn(g.full(t))).tobytes()
        outs.append(Out(dst, "BF16", shape, make))

    def vector(dst: str, src: str, fn=None, dtype="BF16", shape=None):
        t = get(src)
        sh = shape or Gguf.shape(t)

        def make(t=t, fn=fn, dtype=dtype):
            x = g.full(t)
            x = fn(x) if fn else x
            if dtype == "F32":
                yield np.ascontiguousarray(x, dtype=np.float32).tobytes()
                return
            if fn is None and not is_bf16_exact(x):
                raise PackError(f"{t.name}: values are not BF16 exact")
            yield to_bf16(x).tobytes()
        outs.append(Out(dst, dtype, sh, make))

    stream_read = lambda x: logit(x)                                  # noqa: E731
    stream_write = lambda x: logit(x / 2)                             # noqa: E731
    retention = lambda m: -logit(np.clip((1 - np.diag(m).astype(np.float64)) / MAX_FORGET, 1e-7, 1 - 1e-7))   # noqa: E731
    a_log = lambda a: np.log(-a.astype(np.float64))                   # noqa: E731

    dense("tok_embeddings.weight", "token_embd.weight")
    dense("output.weight", "output.weight")
    vector("norm.weight", "output_norm.weight")
    vector("wide_residual_readout.read_logit", "hc_head_read.weight", stream_read)

    for b in plan:
        i, a, f = b["b"], f"layers.{b['mixer_layer']}.", (f"layers.{b['ffn_layer']}." if b["ffn_layer"] is not None else None)
        s = f"blk.{i}."
        vector(a + "attention_norm.weight", s + "attn_norm.weight")
        vector(a + "attention_connection.reader.read_logit", s + "hc_attn_read.weight", stream_read)
        vector(a + "attention_connection.writer.write_logit", s + "hc_attn_write.weight", stream_write)
        vector(a + "attention_connection.writer.discount.retention_logit", s + "hc_attn_mix.weight", retention, shape=[STREAMS])
        at = a + "attention."
        if b["mixer"] == "M":
            back = lambda w: reorder_updates(w, to_release=True)      # noqa: E731
            dense(at + "wq.weight", s + "attn_q.weight")
            dense(at + "wk.weight", s + "attn_k.weight", reorder=True)
            dense(at + "wv.weight", s + "attn_v.weight", reorder=True)
            dense(at + "wo_gate.weight", s + "attn_gate.weight")
            dense(at + "wo.weight", s + "attn_output.weight")
            dense(at + "w_decay.weight", s + "ssm_alpha.weight")
            dense(at + "w_beta.weight", s + "ssm_beta.weight", reorder=True)
            vector(at + "decay.A_log", s + "ssm_a.weight", a_log)
            vector(at + "decay.dt_bias", s + "ssm_dt.bias")
            vector(at + "o_norm.weight", s + "ssm_norm.weight")
            conv = get(s + "ssm_conv1d.weight")
            for part, lo, hi, fn in (("q", 0, 3072, None), ("k", 3072, 12288, back), ("v", 12288, 16896, back)):
                def make(conv=conv, lo=lo, hi=hi, fn=fn):
                    w = g.full(conv)[lo:hi]
                    yield to_bf16(fn(w) if fn else w).tobytes()
                outs.append(Out(f"{at}{part}_conv1d.weight", "BF16", [hi - lo, 4], make))
        else:
            for dst, src in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output")):
                dense(f"{at}{dst}.weight", f"{s}{src}.weight")
            ix = at + "indexer."
            dense(ix + "wq_b.weight", s + "indexer.attn_q_b.weight")
            dense(ix + "wk.weight", s + "indexer.attn_k.weight")
            dense(ix + "weights_proj.weight", s + "indexer.proj.weight")
            vector(ix + "q_input_norm.weight", s + "indexer.q_norm.weight")
            vector(ix + "q_input_norm.bias", s + "indexer.q_norm.bias")
            vector(ix + "k_norm.weight", s + "indexer.k_norm.weight")
            vector(ix + "k_norm.bias", s + "indexer.k_norm.bias")
        if b["ffn"] is None:
            continue
        owner = f if b["ffn"] == "-" else a
        vector(owner + "ffn_norm.weight", s + "ffn_norm.weight")
        vector(owner + "ffn_connection.reader.read_logit", s + "hc_ffn_read.weight", stream_read)
        vector(owner + "ffn_connection.writer.write_logit", s + "hc_ffn_write.weight", stream_write)
        vector(owner + "ffn_connection.writer.discount.retention_logit", s + "hc_ffn_mix.weight", retention, shape=[STREAMS])
        if b["ffn"] == "-":
            dense(f + "ffn.ffn.w1.weight", s + "ffn_up.weight")
            dense(f + "ffn.ffn.w2.weight", s + "ffn_down.weight")
        else:
            vector(a + "gate.weight", s + "ffn_gate_inp.weight")
            vector(a + "router_biases", s + "exp_probs_b.bias", dtype="F32")
            dense(a + "routed_expert_down_proj.weight", s + "ffn_latent_down.weight")
            dense(a + "routed_expert_up_proj.weight", s + "ffn_latent_up.weight")
            vector(a + "routed_expert_norm.weight", s + "ffn_routed_norm.weight")
            dense(a + "shared_experts.w1.weight", s + "ffn_up_shexp.weight")
            dense(a + "shared_experts.w2.weight", s + "ffn_down_shexp.weight")
            vector(a + "shortcut_moe_reader.read_logit", s + "hc_moe_read.weight", stream_read)
            vector(a + "shortcut_moe_pre_norm.weight", s + "ffn_pre_exp_norm.weight")
    return outs, []


def _mat_bytes(rows: int, cols: int, dtype: str) -> int:
    geom = BLOCK_GEOMETRY.get(dtype)
    if geom is not None:
        block, size = geom
        if cols % block:
            raise PackError(f"{dtype}: width {cols} is not a multiple of its block {block}")
        return rows * cols // block * size
    return rows * cols * 2


def expected_sizes(plan: list[dict], outs_by_name: dict[str, Out], vocab: int = 262144, include_mtp: bool = False) -> dict[str, int]:
    """The bytes the engine's loader asks for, by tensor name (engine.cpp load_block / load_mtp and globals)."""
    def mb(name: str, rows: int, cols: int) -> int:
        o = outs_by_name.get(name)
        return _mat_bytes(rows, cols, o.dtype if o is not None else "BF16")

    H, C = HIDDEN, 16896
    want = {"tok_embeddings.weight": mb("tok_embeddings.weight", vocab, H),
            "output.weight": mb("output.weight", vocab, H),
            "norm.weight": H * 2,
            "wide_residual_readout.read_logit": STREAMS * 2}
    for b in plan:
        a = f"layers.{b['mixer_layer']}."
        f = f"layers.{b['ffn_layer']}." if b["ffn_layer"] is not None else None
        want.update({a + "attention_norm.weight": H * 2, a + "attention_connection.reader.read_logit": 6,
                     a + "attention_connection.writer.write_logit": 6,
                     a + "attention_connection.writer.discount.retention_logit": 6})
        at = a + "attention."
        if b["mixer"] == "M":
            want.update({at + "wq.weight": mb(at + "wq.weight", 3072, H),
                         at + "wk.weight": mb(at + "wk.weight", 9216, H),
                         at + "wv.weight": mb(at + "wv.weight", 4608, H),
                         at + "wo_gate.weight": mb(at + "wo_gate.weight", 1536, H),
                         at + "wo.weight": mb(at + "wo.weight", H, 1536),
                         at + "w_decay.weight": mb(at + "w_decay.weight", 24, H),
                         at + "w_beta.weight": mb(at + "w_beta.weight", 72, H),
                         at + "decay.A_log": 48, at + "decay.dt_bias": 48,
                         at + "o_norm.weight": 1536 * 2, at + "q_conv1d.weight": 3072 * 8,
                         at + "k_conv1d.weight": 9216 * 8, at + "v_conv1d.weight": 4608 * 8})
            assert 3072 + 9216 + 4608 == C
        else:
            ix = at + "indexer."
            want.update({at + "wq.weight": mb(at + "wq.weight", 4096, H),
                         at + "wk.weight": mb(at + "wk.weight", 256, H),
                         at + "wv.weight": mb(at + "wv.weight", 256, H),
                         at + "wo.weight": mb(at + "wo.weight", H, 4096),
                         ix + "wq_b.weight": mb(ix + "wq_b.weight", 512, H),
                         ix + "wk.weight": mb(ix + "wk.weight", 128, H),
                         ix + "weights_proj.weight": mb(ix + "weights_proj.weight", 4, H),
                         ix + "q_input_norm.weight": H * 2, ix + "q_input_norm.bias": H * 2,
                         ix + "k_norm.weight": 256, ix + "k_norm.bias": 256})
        if b["ffn"] is None:
            continue
        o = f if b["ffn"] == "-" else a
        want.update({o + "ffn_norm.weight": H * 2, o + "ffn_connection.reader.read_logit": 6,
                     o + "ffn_connection.writer.write_logit": 6, o + "ffn_connection.writer.discount.retention_logit": 6})
        if b["ffn"] == "-":
            want.update({f + "ffn.ffn.w1.weight": mb(f + "ffn.ffn.w1.weight", 12288, H),
                         f + "ffn.ffn.w2.weight": mb(f + "ffn.ffn.w2.weight", H, 12288)})
        else:
            want.update({a + "gate.weight": N_EXPERT * H * 2, a + "router_biases": N_EXPERT * 4,
                         a + "routed_expert_down_proj.weight": mb(a + "routed_expert_down_proj.weight", LATENT, H),
                         a + "routed_expert_norm.weight": LATENT * 2,
                         a + "routed_expert_up_proj.weight": mb(a + "routed_expert_up_proj.weight", H, LATENT),
                         a + "shared_experts.w1.weight": mb(a + "shared_experts.w1.weight", FFN, H),
                         a + "shared_experts.w2.weight": mb(a + "shared_experts.w2.weight", H, FFN),
                         a + "shortcut_moe_reader.read_logit": 6,
                         a + "shortcut_moe_pre_norm.weight": H * 2})
    if include_mtp:
        a = "mtp_layers.0."
        at = a + "attention."
        ix = at + "indexer."
        want.update({"mtp_linear.weight": mb("mtp_linear.weight", H, 2 * H),
                     "mtp_norm.weight": H * 2, "mtp_norm_e.weight": H * 2, "mtp_norm_h.weight": H * 2,
                     a + "attention_norm.weight": H * 2,
                     at + "wq.weight": mb(at + "wq.weight", 4096, H),
                     at + "wk.weight": mb(at + "wk.weight", 256, H),
                     at + "wv.weight": mb(at + "wv.weight", 256, H),
                     at + "wo.weight": mb(at + "wo.weight", H, 4096),
                     ix + "wq_b.weight": mb(ix + "wq_b.weight", 512, H),
                     ix + "wk.weight": mb(ix + "wk.weight", 128, H),
                     ix + "weights_proj.weight": mb(ix + "weights_proj.weight", 4, H),
                     ix + "q_input_norm.weight": H * 2, ix + "q_input_norm.bias": H * 2,
                     ix + "k_norm.weight": 256, ix + "k_norm.bias": 256,
                     a + "ffn_norm.weight": H * 2, a + "shortcut_moe_pre_norm.weight": H * 2,
                     a + "gate.weight": N_EXPERT * H * 2, a + "router_biases": N_EXPERT * 4,
                     a + "routed_expert_down_proj.weight": mb(a + "routed_expert_down_proj.weight", LATENT, H),
                     a + "routed_expert_norm.weight": LATENT * 2,
                     a + "routed_expert_up_proj.weight": mb(a + "routed_expert_up_proj.weight", H, LATENT),
                     a + "shared_experts.w1.weight": mb(a + "shared_experts.w1.weight", FFN, H),
                     a + "shared_experts.w2.weight": mb(a + "shared_experts.w2.weight", H, FFN)})
    return want


# ----------------------------------------------------------------------------------------------------------- experts

_G: Gguf | None = None


def _init_worker(path: str) -> None:
    global _G
    _G = Gguf(Path(path))


def expert_blob(job: tuple[str, str, int]) -> bytes:
    """One routed expert: w1 codes, w1 scales, w2 codes, w2 scales."""
    up_name, dn_name, e = job
    up, down = _G.t[up_name], _G.t[dn_name]
    parts = []
    for t, (rows, cols) in ((up, EXPERT_PART_ROWS[0]), (down, EXPERT_PART_ROWS[1])):
        if t.type_name == "MXFP4":
            eb = rows * (cols // 32) * 17
            raw = _G.raw(t)[e * eb:(e + 1) * eb]
            qs, sc = ggml_mxfp4_to_planar(raw, rows, cols)
        else:
            x = _G.rows(t, e * rows, (e + 1) * rows)
            if x.shape != (rows, cols):
                raise PackError(f"{t.name}: expert rows {x.shape}, expected {(rows, cols)}")
            qs, sc = mxfp4(x)
        parts += [qs.tobytes(), sc.tobytes()]
    blob = b"".join(parts)
    if len(blob) != BLOB_BYTES:
        raise PackError(f"expert blob {len(blob)} bytes, expected {BLOB_BYTES}")
    return blob


def expert_sources(g: Gguf, plan: list[dict]) -> list[tuple[str, str, str]]:
    """List of (label, up_tensor_name, down_tensor_name) for all MoE blocks + optional mtp0."""
    out = [(str(b["mixer_layer"]), f"blk.{b['ffn_b']}.ffn_up_exps.weight", f"blk.{b['ffn_b']}.ffn_down_exps.weight")
           for b in plan if b["ffn"] == "E"]
    if has_mtp_of(g):
        out.append(("mtp0", "mtp.ffn_up_exps.weight", "mtp.ffn_down_exps.weight"))
    return out


def check_experts(g: Gguf, sources: list[tuple[str, str, str]]) -> None:
    allowed = ("MXFP4", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0",
               "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS")
    for _, up_name, dn_name in sources:
        for name, ne in ((up_name, [LATENT, FFN, N_EXPERT]), (dn_name, [FFN, LATENT, N_EXPERT])):
            t = g.t.get(name)
            if t is None or [d for d in t.shape if d != 1] != ne or t.type_name not in allowed:
                raise PackError(f"{name}: {None if t is None else (t.shape, t.type_name)}, expected dims {ne} in {allowed}")


# ----------------------------------------------------------------------------------------------------------- tokenizer

# ----------------------------------------------------------------------------------------------------------- main

def build_plan(g: Gguf, native_iq: bool = False):
    check_metadata(g)
    plan = block_plan(g)
    pattern = pattern_of(plan)
    counts = {c: pattern.count(c) for c in "M*-E"}
    if counts != {"M": 32, "*": 8, "-": 4, "E": 28} or len(pattern) != 72:
        raise PackError(f"layer pattern {pattern} has counts {counts}, expected 32 M, 8 *, 4 -, 28 E")
    esrcs = expert_sources(g, plan)
    check_experts(g, esrcs)
    consumed: set[str] = set()
    trunk_outs, mtp_outs = plan_trunk(g, plan, consumed, native_iq=native_iq)
    for _, up_name, dn_name in esrcs:
        consumed.update({up_name, dn_name})
    left = sorted(set(g.t) - consumed)
    if left:
        raise PackError(f"{len(left)} GGUF tensors are not carried, e.g. {left[:4]}")
    all_outs = trunk_outs + mtp_outs
    outs_by_name = {o.name: o for o in all_outs}
    want = expected_sizes(plan, outs_by_name, vocab_size_of(g), include_mtp=bool(mtp_outs))
    got = {o.name: o.nbytes for o in all_outs}
    problems = [f"{n}: {got.get(n)} bytes, the engine asks for {w}" for n, w in want.items() if got.get(n) != w]
    problems += [f"{n}: written but the engine never asks for it" for n in got if n not in want]
    if problems:
        raise PackError("the tensor plan and the engine disagree:\n  " + "\n  ".join(problems[:12]))
    return plan, pattern, trunk_outs, mtp_outs, esrcs


def layout_text(rows: list[tuple[str, int]]) -> bytes:
    lines = [f"# experts v1: layer offset blob_bytes (n_expert {N_EXPERT}, blob {BLOB_BYTES})"]
    lines += [f"{label} {off} {BLOB_BYTES}" for label, off in rows]
    return ("\n".join(lines) + "\n").encode()


def expert_stream(esrcs: list[tuple[str, str, str]], jobs: int, path: str, native_mxfp4: bool):
    work = [(up, dn, e) for _, up, dn in esrcs for e in range(N_EXPERT)]
    # Native MXFP4 repack is pure memory-bandwidth bit-shuffling: single-process avoids Windows spawn overhead & extra memmaps.
    if native_mxfp4 or jobs <= 1:
        _init_worker(path)
        for idx, w in enumerate(work):
            if idx % 1024 == 0:
                print(f"  experts {idx}/{len(work)}", flush=True)
            yield expert_blob(w)
        return
    with multiprocessing.Pool(jobs, initializer=_init_worker, initargs=(path,)) as pool:
        yield from pool.imap(expert_blob, work, chunksize=4)


def chat_template() -> bytes:
    """The Mistral 5 chat template shipped in the pack's tokenizer/ directory."""
    for p in Path(__file__).resolve().parents:
        f = p / "serve/models/mistral5_chat_template.jinja"
        if f.is_file():
            return f.read_text(encoding="utf-8").encode("utf-8")
    raise PackError("serve/models/mistral5_chat_template.jinja not found")


def pack_native_iq(g: Gguf, src: Path, out: Path, name: str | None, attach: str | None,
                   force: bool, dry_run: bool) -> int:
    plan, pattern, trunk_outs, mtp_outs, esrcs = build_plan(g, native_iq=True)
    if mtp_outs:
        raise PackError("native IQ mode expects the source GGUF to have no MTP")
    vocab, merges, types = tokenizer_files(g)
    labels = [lab for lab, _, _ in esrcs]
    block_bytes, up_types, down_types, experts_total = native_expert_plan(g, esrcs)
    params = params_json(g, pattern)
    old = old_meta = None
    old_path = None
    if attach:
        old, old_meta = native_attach_info(Path(attach), params, labels)
        old_path = Path(attach)
        block_bytes += [BLOB_BYTES]
        up_types += [39]
        down_types += [39]
        labels += ["mtp0"]
        experts_total += BLOB_BYTES * N_EXPERT
    print(f"arch {g.meta('general.architecture')}, pattern {pattern}")
    print(f"native IQ experts: {len(esrcs)} blocks + {1 if attach else 0} MTP x {N_EXPERT}, "
          f"{experts_total / 2**30:.2f} GiB (raw GGUF slices)")
    print(f"trunk: {len(trunk_outs)} tensors, {sum(o.nbytes for o in trunk_outs) / 2**30:.2f} GiB "
          f"(dtypes {sorted({o.dtype for o in trunk_outs})})")
    if attach:
        print(f"copied from {old_path}: mtp {old.sections['mtp'][1] / 2**30:.2f} GiB, "
              f"vision {old.sections['vision'][1] / 2**30:.2f} GiB")
    if dry_run:
        return 0
    if out.exists() and not force:
        print(f"mistral5_gguf_pack: {out} exists (use --force)", file=sys.stderr)
        return 1
    from model_file import ModelWriter, Stream  # noqa: E402

    w = ModelWriter(str(out))
    w.add_bytes("params.json", json.dumps(params, indent=1).encode("utf-8"))
    w.add_bytes("tokenizer/vocab.json", vocab.encode("utf-8"))
    w.add_bytes("tokenizer/merges.txt", merges.encode("utf-8"))
    w.add_bytes("tokenizer/token_type.json", types.encode("utf-8"))
    w.add_bytes("tokenizer/tokenizer.json", json.dumps({"pre": "tekken"}).encode("utf-8"))
    w.add_bytes("tokenizer/chat_template.jinja", chat_template())
    print("writing experts ...", flush=True)
    mtp_source = (old, [lab for lab, _, _ in esrcs]) if old is not None else None
    w.add_chunks("experts", native_expert_stream(g, esrcs, mtp_source))
    w.add_bytes("experts.layout", native_layout_text(labels, block_bytes, up_types, down_types))
    print("writing trunk ...", flush=True)
    trunk_offsets = w.add_parts("trunk", [Stream(o.nbytes, o.make()) for o in trunk_outs])
    tensors_index = {
        "trunk": {o.name: {"dtype": o.dtype, "shape": o.shape, "offset": off, "bytes": o.nbytes}
                  for o, off in zip(trunk_outs, trunk_offsets)}
    }
    if old is not None:
        assert old_path is not None and old_meta is not None
        print("copying mtp ...", flush=True)
        pth, off, size = old.at("mtp")
        w.add_file("mtp", pth, off, size)
        print("copying vision ...", flush=True)
        pth, off, size = old.at("vision")
        w.add_file("vision", pth, off, size)
        tensors_index["mtp"] = old_meta["tensors"]["mtp"]
        tensors_index["vision"] = old_meta["tensors"]["vision"]
    default_name = g.meta("general.name") or f"Mistral 5 Nano ({src.stem})"
    note = ("legacy nemochonk weights carried in their source GGUF quantization where possible; "
            "native IQ experts and dense dequantised by the loader"
            + (f"; MTP and vision copied from {old_path.name}" if old_path is not None else ""))
    config = dict(params)
    if old is not None:
        assert old_meta is not None
        config["vision_encoder"] = old_meta["config"]["vision_encoder"]
    meta = {"arch": ARCH, "name": name or default_name, "config": config,
            "experts": {"blocks": labels, "n_expert": N_EXPERT, "latent": LATENT, "ffn": FFN,
                        "format": "iq_native", "block_bytes": block_bytes,
                        "up_types": up_types, "down_types": down_types},
            "source": {"format": "gguf", "file": src.name, "file_type": g.meta("general.file_type"), "note": note},
            "tensors": tensors_index}
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.close()
    print(f"wrote {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="the nemochonk or mistral5 GGUF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 4), help="worker processes for K-quant experts")
    ap.add_argument("--native-iq", action="store_true", help="keep IQ/K-quant dense and expert slices raw (native IQ loader)")
    ap.add_argument("--attach-from", default=None, help="with --native-iq: copy vision and MTP from another mistral5 pack")
    ap.add_argument("--dry-run", action="store_true", help="check the GGUF header against the engine's loader, write nothing")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    try:
        g = Gguf(Path(a.src))
        if a.native_iq:
            if is_native_mistral5(g):
                raise PackError("--native-iq is for legacy nemochonk GGUFs")
            return pack_native_iq(g, Path(a.src), Path(a.out), a.name, a.attach_from, a.force, a.dry_run)
        if a.attach_from:
            raise PackError("--attach-from needs --native-iq")
        plan, pattern, trunk_outs, mtp_outs, esrcs = build_plan(g)
        vocab, merges, types = tokenizer_files(g)
    except (PackError, KeyError, OSError, ValueError) as err:
        print(f"mistral5_gguf_pack: {err}", file=sys.stderr)
        return 1
    up_types = sorted({g.t[up].type_name for _, up, _ in esrcs})
    dn_types = sorted({g.t[dn].type_name for _, _, dn in esrcs})
    native_mxfp4 = up_types == ["MXFP4"] and dn_types == ["MXFP4"]
    print(f"arch {g.meta('general.architecture')}, pattern {pattern}")
    print(f"experts: {len(esrcs)} blocks x {N_EXPERT}, {len(esrcs) * N_EXPERT * BLOB_BYTES / 2**30:.2f} GiB "
          f"(MXFP4 from {up_types} up, {dn_types} down)")
    print(f"trunk: {len(trunk_outs)} tensors, {sum(o.nbytes for o in trunk_outs) / 2**30:.2f} GiB "
          f"(dtypes {sorted({o.dtype for o in trunk_outs})})")
    if mtp_outs:
        print(f"mtp: {len(mtp_outs)} tensors, {sum(o.nbytes for o in mtp_outs) / 2**30:.2f} GiB")
    if a.dry_run:
        return 0
    if os.path.exists(a.out) and not a.force:
        print(f"mistral5_gguf_pack: {a.out} exists (use --force)", file=sys.stderr)
        return 1

    from model_file import ModelWriter, Stream  # noqa: E402

    params = params_json(g, pattern)
    w = ModelWriter(a.out)
    w.add_bytes("params.json", json.dumps(params, indent=1).encode("utf-8"))
    w.add_bytes("tokenizer/vocab.json", vocab.encode("utf-8"))
    w.add_bytes("tokenizer/merges.txt", merges.encode("utf-8"))
    w.add_bytes("tokenizer/token_type.json", types.encode("utf-8"))
    w.add_bytes("tokenizer/tokenizer.json", json.dumps({"pre": "tekken"}).encode("utf-8"))
    w.add_bytes("tokenizer/chat_template.jinja", chat_template())
    print("writing experts ...", flush=True)
    w.add_chunks("experts", expert_stream(esrcs, a.jobs, a.src, native_mxfp4))
    labels = [lab for lab, _, _ in esrcs]
    w.add_bytes("experts.layout", layout_text([(lab, i * N_EXPERT * BLOB_BYTES) for i, lab in enumerate(labels)]))
    print("writing trunk ...", flush=True)
    trunk_offsets = w.add_parts("trunk", [Stream(o.nbytes, o.make()) for o in trunk_outs])
    tensors_index = {
        "trunk": {o.name: {"dtype": o.dtype, "shape": o.shape, "offset": off, "bytes": o.nbytes}
                  for o, off in zip(trunk_outs, trunk_offsets)}
    }
    if mtp_outs:
        print("writing mtp ...", flush=True)
        mtp_offsets = w.add_parts("mtp", [Stream(o.nbytes, o.make()) for o in mtp_outs])
        tensors_index["mtp"] = {o.name: {"dtype": o.dtype, "shape": o.shape, "offset": off, "bytes": o.nbytes}
                                for o, off in zip(mtp_outs, mtp_offsets)}
    default_name = g.meta("general.name") or f"Mistral 5 Nano ({Path(a.src).stem})"
    note = ("native MXFP4 experts repacked losslessly, Q8_0 dense weights carried directly"
            if is_native_mistral5(g)
            else "dequantised K-quant weights as BF16, experts requantised to MXFP4, wide-residual logits recovered")
    meta = {"arch": ARCH, "name": a.name or default_name, "config": params,
            "experts": {"blocks": labels, "n_expert": N_EXPERT, "latent": LATENT, "ffn": FFN, "blob_bytes": BLOB_BYTES,
                        "format": "mxfp4_planar"},
            "source": {"format": "gguf", "file": Path(a.src).name, "file_type": g.meta("general.file_type"), "note": note},
            "tensors": tensors_index}
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
