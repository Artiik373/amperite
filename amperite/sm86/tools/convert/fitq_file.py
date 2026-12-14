"""FITQ 1.0 .fitq container: the header, the records and the reference decode (numpy only).

Format: https://github.com/Morrowmake/fitq/blob/main/FORMAT.md (spec CC BY 4.0, Copyright 2026 Morrowmake).

A matrix is stored as W~ = V W U^T in a rotated basis: `rotated()` gives W~ as fp32, `weight()` W itself.
"""
from __future__ import annotations

import json
import struct

import numpy as np

# code: (bits a step kS, coarse bits a step, window L, fine bits f, coarse factor sc, fine factor delta, centre * 256)
CODES = {
    "t2": (8, 8, 32, 0, 1, 0, 32347), "t2p5": (10, 10, 32, 0, 1, 0, 32347), "t3": (12, 12, 32, 0, 1, 0, 32347),
    "t3p5": (14, 6, 24, 2, 1, 4, 5376), "t4": (16, 8, 32, 2, 1, 4, 7296),
    "t5": (20, 8, 32, 3, 4, 7, 29312), "t6": (24, 8, 32, 4, 4, 3, 28800),
}
K_SYAV = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], np.uint32)
K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], np.uint32)
K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], np.uint32)
TILE = 16  # a matrix is cut into TILE x TILE tiles, one stream each


def ring_words(code: str, n_values: int) -> int:
    """u32 words of one stream of n_values weights."""
    return (n_values // 4 * CODES[code][0] + 31) // 32


def _fine(wf: np.ndarray, f: int, n_steps: int) -> np.ndarray:
    t = np.arange(n_steps)
    if f == 2:
        return (wf[:, t >> 2] >> (2 * (t & 3)).astype(np.uint32)) & 0x03030303
    if f == 4:
        return (wf[:, t >> 1] >> (4 * (t & 1)).astype(np.uint32)) & 0x0F0F0F0F
    u = wf.reshape(len(wf), -1, 3)
    u0, u1, u2 = u[:, :, 0], u[:, :, 1], u[:, :, 2]
    m7 = 0x07070707
    steps = (u0 & m7, (u0 >> 3) & m7, u1 & m7, (u1 >> 3) & m7, u2 & m7, (u2 >> 3) & m7,
             ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404),
             ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606))
    return np.stack(steps, axis=2).reshape(len(wf), n_steps)


def decode(words: np.ndarray, code: str, n_values: int) -> np.ndarray:
    """[R, W] u32 streams -> [R, n_values] u8 values, in ring order."""
    ks, ks_c, L, f, sc, delta, _ = CODES[code]
    n_steps = n_values // 4
    R = len(words)
    B = n_steps * ks_c
    coarse = words[:, :(B + 31) // 32]
    bits = np.unpackbits(coarse.astype(">u4").view(np.uint8).reshape(R, -1), axis=1)[:, :B]   # MSB first
    # step t reads the L bits that end just before bit (t + 1) * kS_c of the circular stream
    idx = (((np.arange(n_steps) + 1) * ks_c - L)[:, None] + np.arange(L)) % B
    win = np.zeros((R, n_steps, 32), np.uint8)
    win[:, :, 32 - L:] = bits[:, idx]
    x = np.packbits(win, axis=2).view(">u4").reshape(R, n_steps).astype(np.uint32)
    phase = np.arange(n_steps) & 3
    if f == 0:
        r1 = x * K_SYAV[phase]
        r = (r1 & 0x87878787) * np.uint32(0x11) + r1
    else:
        a = x * K0[phase]
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        if code != "t3p5":
            c = c + ((x * K1[phase]) & 0x0F0F0F0F)
        r = c * np.uint32(sc) + _fine(words[:, coarse.shape[1]:], f, n_steps) * np.uint32(delta)
    return r.astype("<u4").view(np.uint8).reshape(R, n_values)


def signs(bits: np.ndarray, n: int) -> np.ndarray:
    """A sign part (u32 words, bit 1 = negate) as +1 / -1 fp64 [n]."""
    b = np.unpackbits(bits.astype("<u4").view(np.uint8), bitorder="little")[:n]
    return 1.0 - 2.0 * b.astype(np.float64)


def had(x: np.ndarray, block: int) -> np.ndarray:
    """Orthonormal Sylvester-Hadamard on each block of the last axis (its own inverse)."""
    y = x.reshape(*x.shape[:-1], -1, block).copy()
    h = 1
    while h < block:
        z = y.reshape(*y.shape[:-1], -1, 2, h)
        a, b = z[..., 0, :].copy(), z[..., 1, :]
        z[..., 0, :] = a + b
        z[..., 1, :] = a - b
        h *= 2
    return (y / np.sqrt(block)).reshape(x.shape)


class FitqFile:
    """An open .fitq file: `tensors[name]` is the header record, the methods read its parts."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            magic, version, n = struct.unpack("<4sIQ", fh.read(16))
            if magic != b"FITQ" or version != 1:
                raise ValueError(f"{path}: not a FITQ version 1 file")
            header = json.loads(fh.read(n))
        self.meta = header["meta"]
        t = header["tensors"]
        self.tensors = t if isinstance(t, dict) else {r["name"]: r for r in t}
        self.base = 16 + n
        self.data = np.memmap(path, np.uint8, "r")
        end = max(o + b for r in self.tensors.values() for o, b in r["parts"].values())
        if len(self.data) != self.base + end:
            raise ValueError(f"{path}: {len(self.data)} bytes, the header describes {self.base + end}")

    def part(self, name: str, part: str, dtype=np.uint8) -> np.ndarray:
        off, nbytes = self.tensors[name]["parts"][part]
        return np.frombuffer(self.data, dtype, nbytes // np.dtype(dtype).itemsize, self.base + off)

    def values(self, name: str, rows: slice = slice(None)) -> np.ndarray:
        """The u8 values of a packed or plain8 matrix, [N, K] (`rows`: whole tiles only for packed)."""
        rec = self.tensors[name]
        N, K = rec["shape"]
        r0, r1, _ = rows.indices(N)
        if rec["kind"] == "plain8":
            return self.part(name, "u8").reshape(N, K)[r0:r1]
        if r0 % TILE or r1 % TILE:
            raise ValueError(f"{name}: rows {r0}..{r1} are not whole tiles")
        W = ring_words(rec["code"], TILE * TILE)
        streams = self.part(name, "streams", np.uint32).reshape(N // TILE, K // TILE, W)[r0 // TILE:r1 // TILE]
        q = decode(streams.reshape(-1, W), rec["code"], TILE * TILE)
        q = q.reshape(-1, K // TILE, TILE, TILE)
        return q.transpose(0, 2, 1, 3).reshape(r1 - r0, K)

    def rotated(self, name: str, rows: slice = slice(None)) -> np.ndarray:
        """W~ as fp32: the stored values, centred and scaled."""
        rec = self.tensors[name]
        q = self.values(name, rows).astype(np.float32)
        s_row = self.part(name, "s_row", np.float16)[rows].astype(np.float32)[:, None]
        if rec["kind"] == "plain8":
            return s_row * (q - np.float32(128))
        return (q - np.float32(CODES[rec["code"]][6] / 256)) * np.float32(rec["unit"]) * s_row

    def in_signs(self, name: str) -> np.ndarray:
        sign = self.tensors[name]["sign_in"]
        return signs(self.part(sign, "bits", np.uint32), self.tensors[sign]["n"])

    def weight(self, name: str) -> np.ndarray:
        """W in the original basis, fp32 [N, K] (the whole matrix)."""
        rec = self.tensors[name]
        w = self.rotated(name).astype(np.float64)
        if rec["rot_in"] > 1:
            w = had(w, rec["rot_in"]) * self.in_signs(name)
        if rec["rot_out"] > 1:
            w = had(w.T, rec["rot_out"]).T * signs(self.part(name, "out_signs", np.uint32), len(w))[:, None]
        return w.astype(np.float32)

    def table(self, name: str, rows) -> np.ndarray:
        """Rows of an int8row or packedrow lookup table, fp32."""
        rec = self.tensors[name]
        R, d = rec["shape"]
        scale = self.part(name, "scale", np.float16)[rows].astype(np.float32).reshape(-1, 1)
        if rec["kind"] == "int8row":
            u = self.part(name, "u8").reshape(R, d)[rows].reshape(-1, d)
            return scale * (u.astype(np.float32) - np.float32(128))
        code = rec["code"]
        full, tail = d // 256, d % 256
        stride = full * ring_words(code, 256) + (ring_words(code, tail) if tail else 0)
        s = self.part(name, "streams", np.uint32).reshape(R, stride)[rows].reshape(-1, stride)
        W = ring_words(code, 256)
        q = [decode(s[:, p * W:(p + 1) * W], code, 256) for p in range(full)]
        if tail:
            q.append(decode(s[:, full * W:], code, tail))
        q = np.concatenate(q, axis=1).astype(np.float32)
        return (q - np.float32(CODES[code][6] / 256)) * np.float32(rec["unit"]) * scale
