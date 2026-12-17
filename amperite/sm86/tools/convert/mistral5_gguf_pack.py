#!/usr/bin/env python3
"""Build the .basalt pack of Mistral 5 Nano from a llama.cpp `nemochonk` GGUF (a K-quant build of the release).

    python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src X.gguf --out models/Mistral5-Nano-gguf.basalt [--dry-run] [--jobs N]

The pack has the layout `mistral5_pack.py` writes and the engine reads, in the release's tensor names. The GGUF is not the release,
so this converter changes values; each change is listed here and printed by --dry-run:

  dense tensors   K-quant blocks are dequantised (tools/ggufq.py) and rounded to BF16, round to nearest even. F32 norms, the gate,
                  the conv and dt_bias hold BF16 values exactly and are written as BF16 without change.
  experts         Q3_K / Q4_K rows are dequantised and requantised to MXFP4 (E2M1 values, one E8M0 scale per 32, the scale
                  that gives the lower squared error of two candidates): the engine's expert kernels read only that layout.
  wide residual   llama.cpp stores sigmoid(read_logit), 2 * sigmoid(write_logit) and diag(1 - max_forget * sigmoid(-retention_logit)):
                  the logits are recovered from them (F16 for the retention matrix) and rounded to BF16. max_forget is 0.1; every
                  retention diagonal of the file is at least 0.8999, which fits it.
  A_log           llama.cpp stores -exp(A_log); A_log = log(-a), rounded to BF16.
  update order    llama.cpp stores wk, wv, w_beta and the k and v conv rows as (update, head, ...); the release has (head, update, ...).
                  The rows are put back in the release's order. q, k and v conv rows are split from the joined [16896][4] weight.
  absent          the MTP head and the vision encoder are not in the GGUF: the pack has neither, so it runs without drafting.
  tokenizer       the GGUF's byte-level BPE tables, as stored.

Sections: meta, params.json (built from the GGUF's keys), tokenizer/*, experts, experts.layout, trunk (see amperite/docs/mistral5).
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
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402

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


class PackError(Exception):
    pass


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

def block_plan(g: Gguf) -> list[dict]:
    """The blocks of the file with the release's sublayer numbers: a mixer, then a dense or MoE feed-forward when the block has one."""
    n = int(g.meta("nemochonk.block_count"))
    kv = g.meta("nemochonk.attention.head_count_kv")
    ff = g.meta("nemochonk.feed_forward_length")
    fe = g.meta("nemochonk.expert_feed_forward_length")
    if not (len(kv) == len(ff) == len(fe) == n):
        raise PackError("per-block metadata arrays do not match block_count")
    out, sub = [], 0
    for b in range(n):
        blk = {"b": b, "mixer": "*" if kv[b] else "M", "mixer_layer": sub, "ffn": None, "ffn_layer": None}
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


def params_json(g: Gguf, pattern: str) -> dict:
    """The release's params.json keys the engine and the converter read, from the GGUF's metadata."""
    m = g.meta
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
    """One tensor of the trunk: its release name, dtype, shape, and a function giving its BF16 or F32 bytes."""

    def __init__(self, name, dtype, shape, make):
        self.name, self.dtype, self.shape, self.make = name, dtype, list(shape), make

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * (4 if self.dtype == "F32" else 2)


def plan_trunk(g: Gguf, plan: list[dict], consumed: set[str]) -> list[Out]:
    outs: list[Out] = []

    def get(name: str) -> TensorInfo:
        if name not in g.t:
            raise PackError(f"the GGUF has no tensor {name}")
        consumed.add(name)
        return g.t[name]

    def dense(dst: str, src: str, fn=None):
        """A matrix as BF16: dequantised rows, in chunks; `fn` reorders the whole tensor."""
        t = get(src)
        shape = Gguf.shape(t)
        if fn is None:
            def make(t=t, shape=shape):
                n = shape[0]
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
            dense(at + "wk.weight", s + "attn_k.weight", back)
            dense(at + "wv.weight", s + "attn_v.weight", back)
            dense(at + "wo_gate.weight", s + "attn_gate.weight")
            dense(at + "wo.weight", s + "attn_output.weight")
            dense(at + "w_decay.weight", s + "ssm_alpha.weight")
            dense(at + "w_beta.weight", s + "ssm_beta.weight", back)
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
    return outs


def expected_sizes(plan: list[dict], vocab: int = 262144) -> dict[str, int]:
    """The bytes the engine's loader asks for, by tensor name (engine.cpp load_block and the globals)."""
    H, C = HIDDEN, 16896
    want = {"tok_embeddings.weight": vocab * H * 2, "output.weight": vocab * H * 2, "norm.weight": H * 2,
            "wide_residual_readout.read_logit": STREAMS * 2}
    for b in plan:
        a = f"layers.{b['mixer_layer']}."
        f = f"layers.{b['ffn_layer']}." if b["ffn_layer"] is not None else None
        want.update({a + "attention_norm.weight": H * 2, a + "attention_connection.reader.read_logit": 6,
                     a + "attention_connection.writer.write_logit": 6,
                     a + "attention_connection.writer.discount.retention_logit": 6})
        at = a + "attention."
        if b["mixer"] == "M":
            want.update({at + "wq.weight": 3072 * H * 2, at + "wk.weight": 9216 * H * 2, at + "wv.weight": 4608 * H * 2,
                         at + "wo_gate.weight": 1536 * H * 2, at + "wo.weight": H * 1536 * 2, at + "w_decay.weight": 24 * H * 2,
                         at + "w_beta.weight": 72 * H * 2, at + "decay.A_log": 48, at + "decay.dt_bias": 48,
                         at + "o_norm.weight": 1536 * 2, at + "q_conv1d.weight": 3072 * 8, at + "k_conv1d.weight": 9216 * 8,
                         at + "v_conv1d.weight": 4608 * 8})
            assert 3072 + 9216 + 4608 == C
        else:
            ix = at + "indexer."
            want.update({at + "wq.weight": 4096 * H * 2, at + "wk.weight": 256 * H * 2, at + "wv.weight": 256 * H * 2,
                         at + "wo.weight": H * 4096 * 2, ix + "wq_b.weight": 512 * H * 2, ix + "wk.weight": 128 * H * 2,
                         ix + "weights_proj.weight": 4 * H * 2, ix + "q_input_norm.weight": H * 2, ix + "q_input_norm.bias": H * 2,
                         ix + "k_norm.weight": 256, ix + "k_norm.bias": 256})
        if b["ffn"] is None:
            continue
        o = f if b["ffn"] == "-" else a
        want.update({o + "ffn_norm.weight": H * 2, o + "ffn_connection.reader.read_logit": 6,
                     o + "ffn_connection.writer.write_logit": 6, o + "ffn_connection.writer.discount.retention_logit": 6})
        if b["ffn"] == "-":
            want.update({f + "ffn.ffn.w1.weight": 12288 * H * 2, f + "ffn.ffn.w2.weight": H * 12288 * 2})
        else:
            want.update({a + "gate.weight": N_EXPERT * H * 2, a + "router_biases": N_EXPERT * 4,
                         a + "routed_expert_down_proj.weight": LATENT * H * 2, a + "routed_expert_norm.weight": LATENT * 2,
                         a + "routed_expert_up_proj.weight": H * LATENT * 2, a + "shared_experts.w1.weight": FFN * H * 2,
                         a + "shared_experts.w2.weight": H * FFN * 2, a + "shortcut_moe_reader.read_logit": 6,
                         a + "shortcut_moe_pre_norm.weight": H * 2})
    return want


# ----------------------------------------------------------------------------------------------------------- experts

_G: Gguf | None = None


def _init_worker(path: str) -> None:
    global _G
    _G = Gguf(Path(path))


def expert_blob(job: tuple[int, int]) -> bytes:
    """One routed expert of block `b`: w1 codes, w1 scales, w2 codes, w2 scales."""
    b, e = job
    up, down = _G.t[f"blk.{b}.ffn_up_exps.weight"], _G.t[f"blk.{b}.ffn_down_exps.weight"]
    parts = []
    for t, (rows, cols) in ((up, EXPERT_PART_ROWS[0]), (down, EXPERT_PART_ROWS[1])):
        x = _G.rows(t, e * rows, (e + 1) * rows)
        if x.shape != (rows, cols):
            raise PackError(f"{t.name}: expert rows {x.shape}, expected {(rows, cols)}")
        qs, sc = mxfp4(x)
        parts += [qs.tobytes(), sc.tobytes()]
    blob = b"".join(parts)
    if len(blob) != BLOB_BYTES:
        raise PackError(f"expert blob {len(blob)} bytes, expected {BLOB_BYTES}")
    return blob


def check_experts(g: Gguf, plan: list[dict]) -> None:
    for b in plan:
        if b["ffn"] != "E":
            continue
        for name, ne in ((f"blk.{b['b']}.ffn_up_exps.weight", [LATENT, FFN, N_EXPERT]), (f"blk.{b['b']}.ffn_down_exps.weight", [FFN, LATENT, N_EXPERT])):
            t = g.t.get(name)
            if t is None or [d for d in t.shape if d != 1] != ne or t.type_name not in ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
                raise PackError(f"{name}: {None if t is None else (t.shape, t.type_name)}, expected dims {ne} in a ggml block type")


# ----------------------------------------------------------------------------------------------------------- tokenizer

def tokenizer_files(g: Gguf) -> tuple[str, str, str]:
    toks, merges, types = g.meta("tokenizer.ggml.tokens"), g.meta("tokenizer.ggml.merges"), g.meta("tokenizer.ggml.token_type")
    if g.meta("tokenizer.ggml.model") != "gpt2" or g.meta("tokenizer.ggml.pre") != "tekken-num3":
        raise PackError(f"tokenizer {g.meta('tokenizer.ggml.model')}/{g.meta('tokenizer.ggml.pre')}, expected gpt2/tekken-num3")
    if not (len(toks) == len(types) == 262144) or len(set(toks)) != len(toks):
        raise PackError("the GGUF vocabulary is not 262144 distinct tokens with a type each")
    vocab = json.dumps({t: i for i, t in enumerate(toks)}, ensure_ascii=False, separators=(",", ":"))
    return vocab, "\n".join(merges) + "\n", json.dumps(list(types), separators=(",", ":"))


# ----------------------------------------------------------------------------------------------------------- main

def build_plan(g: Gguf):
    check_metadata(g)
    plan = block_plan(g)
    pattern = pattern_of(plan)
    counts = {c: pattern.count(c) for c in "M*-E"}
    if counts != {"M": 32, "*": 8, "-": 4, "E": 28} or len(pattern) != 72:
        raise PackError(f"layer pattern {pattern} has counts {counts}, expected 32 M, 8 *, 4 -, 28 E")
    check_experts(g, plan)
    consumed: set[str] = set()
    outs = plan_trunk(g, plan, consumed)
    for b in plan:
        if b["ffn"] == "E":
            consumed.update({f"blk.{b['b']}.ffn_up_exps.weight", f"blk.{b['b']}.ffn_down_exps.weight"})
    left = sorted(set(g.t) - consumed)
    if left:
        raise PackError(f"{len(left)} GGUF tensors are not carried, e.g. {left[:4]}")
    want = expected_sizes(plan, int(g.meta("nemochonk.vocab_size")))
    got = {o.name: o.nbytes for o in outs}
    problems = [f"{n}: {got.get(n)} bytes, the engine asks for {w}" for n, w in want.items() if got.get(n) != w]
    problems += [f"{n}: written but the engine never asks for it" for n in got if n not in want]
    if problems:
        raise PackError("the tensor plan and the engine disagree:\n  " + "\n  ".join(problems[:12]))
    return plan, pattern, outs


def layout_text(rows: list[tuple[str, int]]) -> bytes:
    lines = [f"# experts v1: layer offset blob_bytes (n_expert {N_EXPERT}, blob {BLOB_BYTES})"]
    lines += [f"{label} {off} {BLOB_BYTES}" for label, off in rows]
    return ("\n".join(lines) + "\n").encode()


def expert_stream(plan: list[dict], jobs: int, path: str):
    work = [(b["b"], e) for b in plan if b["ffn"] == "E" for e in range(N_EXPERT)]
    if jobs <= 1:
        _init_worker(path)
        for w in work:
            yield expert_blob(w)
        return
    with multiprocessing.Pool(jobs, initializer=_init_worker, initargs=(path,)) as pool:
        yield from pool.imap(expert_blob, work, chunksize=4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="the nemochonk GGUF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) - 4), help="worker processes for the experts")
    ap.add_argument("--dry-run", action="store_true", help="check the GGUF header against the engine's loader, write nothing")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    try:
        g = Gguf(Path(a.src))
        plan, pattern, outs = build_plan(g)
        tokenizer_files(g)
    except (PackError, KeyError, OSError, ValueError) as err:
        print(f"mistral5_gguf_pack: {err}", file=sys.stderr)
        return 1
    n_moe = sum(b["ffn"] == "E" for b in plan)
    print(f"pattern {pattern}")
    print(f"experts: {n_moe} blocks x {N_EXPERT}, {n_moe * N_EXPERT * BLOB_BYTES / 2**30:.2f} GiB (MXFP4 from "
          f"{sorted({g.t[f'blk.{b['b']}.ffn_up_exps.weight'].type_name for b in plan if b['ffn'] == 'E'})} up, "
          f"{sorted({g.t[f'blk.{b['b']}.ffn_down_exps.weight'].type_name for b in plan if b['ffn'] == 'E'})} down)")
    print(f"trunk: {len(outs)} tensors, {sum(o.nbytes for o in outs) / 2**30:.2f} GiB")
    if a.dry_run:
        return 0
    if os.path.exists(a.out) and not a.force:
        print(f"mistral5_gguf_pack: {a.out} exists (use --force)", file=sys.stderr)
        return 1

    from model_file import ModelWriter, Stream  # noqa: E402

    params = params_json(g, pattern)
    vocab, merges, types = tokenizer_files(g)
    w = ModelWriter(a.out)
    w.add_bytes("params.json", json.dumps(params, indent=1).encode("utf-8"))
    w.add_bytes("tokenizer/vocab.json", vocab.encode("utf-8"))
    w.add_bytes("tokenizer/merges.txt", merges.encode("utf-8"))
    w.add_bytes("tokenizer/token_type.json", types.encode("utf-8"))
    w.add_bytes("tokenizer/tokenizer.json", json.dumps({"pre": "tekken"}).encode("utf-8"))
    print("writing experts ...", flush=True)
    w.add_chunks("experts", expert_stream(plan, a.jobs, a.src))
    labels = [str(b["mixer_layer"]) for b in plan if b["ffn"] == "E"]
    w.add_bytes("experts.layout", layout_text([(lab, i * N_EXPERT * BLOB_BYTES) for i, lab in enumerate(labels)]))
    print("writing trunk ...", flush=True)
    offsets = w.add_parts("trunk", [Stream(o.nbytes, o.make()) for o in outs])
    index = {o.name: {"dtype": o.dtype, "shape": o.shape, "offset": off, "bytes": o.nbytes} for o, off in zip(outs, offsets)}
    meta = {"arch": ARCH, "name": a.name or "Mistral 5 Nano (NemoChonk 95B-A7B Preview, GGUF Q3_K_M)", "config": params,
            "experts": {"blocks": labels, "n_expert": N_EXPERT, "latent": LATENT, "ffn": FFN, "blob_bytes": BLOB_BYTES,
                        "format": "mxfp4_planar"},
            "source": {"format": "gguf", "file": Path(a.src).name, "file_type": g.meta("general.file_type"),
                       "note": "dequantised K-quant weights as BF16, experts requantised to MXFP4, wide-residual logits recovered"},
            "tensors": {"trunk": index}}
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
