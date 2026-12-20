"""Qwen4 BF16 checkpoint experts as Q4_U (type 50) for the sm_86 runtime.

Each matrix is quantized per 256-value block to an affine 4-bit grid (weight = d * q - min, q in 0..15), choosing the
block range by least-squares refinement of the exact min/max and a 2.8-sigma clipped range.  The matrix is stored in the
16-row / 256-K mma.m16n8k64 fragment layout of q4u_sm86.cu (133 B per 256 weights).
"""
from __future__ import annotations

import numpy as np

import model_sections as S
from checkpoint_experts import CheckpointExperts, _source_matrix
from checkpoint_file import bounded_imap

TYPE_Q4U = 50
Q4U_BLOCK_BYTES = 133


def q4u_matrix_bytes(rows: int, K: int) -> int:
    if rows <= 0 or K <= 0 or rows % 16 or K % 256:
        raise S.ConvertError(f"Q4_U matrix shape [{rows}, {K}] is not a multiple of [16, 256]")
    return rows * (K // 256) * Q4U_BLOCK_BYTES


def _fit_blocks(xb: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Least-squares-refined affine 4-bit fit to each row of xb from the starting [lo, hi] range (lo, hi are 1-D)."""
    width = hi - lo
    valid = width > 0.0
    d = np.where(valid, width / 15.0, 0.0).astype(np.float32)
    off = lo.astype(np.float32)

    def quant(o, w):
        safe = np.where(w > 0.0, w, 1.0)
        q = np.where((w > 0.0)[:, None], np.rint((xb - o[:, None]) / safe[:, None]), 0.0)
        return np.clip(q, 0.0, 15.0, out=q)

    q = quant(off, d)
    xm = xb.mean(axis=1)
    for _ in range(2):
        qm = q.mean(axis=1)
        dq = q - qm[:, None]
        dx = xb - xm[:, None]
        cov = (dq * dx).sum(axis=1)
        var = (dq * dq).sum(axis=1)
        d = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 0.0).astype(np.float32)
        np.maximum(d, 0.0, out=d)
        off = (xm - d * qm).astype(np.float32)
        q = quant(off, d)
    recon = off[:, None] + d[:, None] * q
    err = ((xb - recon) ** 2).sum(axis=1)
    return q.astype(np.uint8), d, off, err


def q4u_matrix(x: np.ndarray) -> bytes:
    """A float matrix [rows, K] (K a multiple of 256, rows of 16) as one Q4_U blob."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Q4_U matrix is not 2-D: {x.shape}")
    rows, K = x.shape
    if rows == 0 and K == 0:
        return b""
    if rows <= 0 or K <= 0 or rows % 16 or K % 256:
        raise ValueError(f"Q4_U matrix shape {list(x.shape)} is not a multiple of [16, 256]")
    if not np.isfinite(x).all():
        raise ValueError("Q4_U matrix has a non-finite value")
    nu, tiles = K // 256, rows // 16
    xb = x.reshape(rows * nu, 256)
    lo = xb.min(axis=1)
    hi = xb.max(axis=1)
    q0, d0, o0, e0 = _fit_blocks(xb, lo, hi)
    mean = xb.mean(axis=1)
    std = xb.std(axis=1)
    q1, d1, o1, e1 = _fit_blocks(xb, mean - 2.8 * std, mean + 2.8 * std)
    pick = e1 < e0
    q = np.where(pick[:, None], q1, q0)
    d = np.where(pick, d1, d0).astype(np.float32)
    off = np.where(pick, o1, o0).astype(np.float32)

    d16 = d.astype(np.float16)
    dmin16 = (-off).astype(np.float16)
    # quantize once more against the half-precision parameters the kernel reads
    dr = d16.astype(np.float32)
    offr = -(dmin16.astype(np.float32))
    safe = np.where(dr > 0.0, dr, 1.0)
    q = np.where((dr > 0.0)[:, None], np.rint((xb - offr[:, None]) / safe[:, None]), 0.0)
    np.clip(q, 0.0, 15.0, out=q)
    q = q.astype(np.uint8)

    # q layout: [tiles, r_hi(2), r_lo(8), nu, j(4), hi_nib(2), word(2), t(4), b(4)]
    qr = (q.reshape(tiles, 2, 8, nu, 4, 2, 2, 4, 4) ^ np.uint8(8))
    low = qr[:, :, :, :, :, 0, :, :, :]
    high = qr[:, :, :, :, :, 1, :, :, :]
    bts = np.ascontiguousarray(low | (high << np.uint8(4)))
    xq = np.ascontiguousarray(bts.transpose(0, 3, 4, 2, 6, 5, 1, 7)).view("<u4")
    if xq.nbytes != rows * nu * 128:
        raise ValueError("Q4_U xq layout size mismatch")

    d_mat = np.ascontiguousarray(d16.reshape(tiles, 16, nu).transpose(0, 2, 1)).view("<u2")
    m_mat = np.ascontiguousarray(dmin16.reshape(tiles, 16, nu).transpose(0, 2, 1)).view("<u2")
    xd = (d_mat.astype(np.uint32) | (m_mat.astype(np.uint32) << 16)).astype("<u4")
    xm = np.ones((tiles, nu, 16), dtype=np.uint8)
    return xq.tobytes() + xd.tobytes() + xm.tobytes()


def _q4u_expert_job(entries):
    out = []
    for ex in entries:
        for ent in ex:
            x = _source_matrix(ent)
            if isinstance(x, str):
                return x
            try:
                out.append(q4u_matrix(x))
            except ValueError as err:
                return str(err)
    return b"".join(out)


class ExpertsQ4U:
    """Every routed expert layer of a BF16 Qwen4 checkpoint rounded once to Q4_U (gate, up and down alike)."""

    GROUP = 4

    def __init__(self, ck, layers: list[int]):
        ce = CheckpointExperts(ck)
        if not ce.quantized or ce.source_form != "bf16":
            raise S.ConvertError("--experts-q4u rounds a BF16 checkpoint's experts; this checkpoint's are not BF16")
        tc = ck.text
        self.h, self.ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        if self.h % 256 or self.ff % 256:
            raise S.ConvertError(f"Q4_U experts need widths that are multiples of 256, not {self.h} x {self.ff}")
        self.n_layers, self.n_expert = ce.n_layers, ce.n_expert
        bad = sorted(set(layers) - set(range(self.n_layers)))
        if bad:
            raise S.ConvertError(f"--experts-q4u: layers {bad} do not exist (the model has {self.n_layers})")
        if sorted(set(layers)) != list(range(self.n_layers)):
            raise S.ConvertError(f"--experts-q4u without a base pack names every layer (0-{self.n_layers - 1})")
        self.entries = [[[ex[r] for r in range(3)] for ex in layer] for layer in ce.entries]
        self.blob = 2 * q4u_matrix_bytes(self.ff, self.h) + q4u_matrix_bytes(self.h, self.ff)
        self.layout = [(l, TYPE_Q4U, TYPE_Q4U, l * self.blob * self.n_expert, self.blob)
                       for l in range(self.n_layers)]
        self.total = self.n_layers * self.n_expert * self.blob

    def layout_text(self) -> bytes:
        head = ("# experts v6: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); "
                "a Q4_U blob is [gate | up | down] in 16-row fragment tiles (133 B / 256 weights)\n"
                % (self.n_expert, self.total))
        return (head + "".join("%d %d %d %d %d\n" % x for x in self.layout)).encode("utf-8")

    def parts(self, pool, depth: int = 16):
        from model_file import Stream
        for l, _, _, _, bb in self.layout:
            def chunks(l=l):
                jobs = (self.entries[l][s:s + self.GROUP] for s in range(0, self.n_expert, self.GROUP))
                for b in bounded_imap(pool, _q4u_expert_job, jobs, depth):
                    if isinstance(b, str):
                        raise S.ConvertError(f"layer {l}: {b}")
                    yield b
            yield Stream(bb * self.n_expert, chunks())

    def repack_text(self) -> str:
        return ("rounded once from the BF16 weights to Q4_U (type 50; gate, up and down): each 256 weights one affine "
                "4-bit block (d, min in fp16, min_scale 1), optimal range from least-squares refinement of min/max "
                "and a 2.8-sigma clip; 16-row mma.m16n8k64 fragment layout, 133 B / 256 weights, no tail")
