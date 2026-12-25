"""Tests of the GGUF converter's numerics and block plan (no GGUF file needed)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mistral5_gguf_pack as P  # noqa: E402


class Fake:
    def __init__(self, kv, ff, fe):
        self.m = {"nemochonk.block_count": len(kv), "nemochonk.attention.head_count_kv": kv,
                  "nemochonk.feed_forward_length": ff, "nemochonk.expert_feed_forward_length": fe}

    def meta(self, k, d=None):
        return self.m.get(k, d)


class Numerics(unittest.TestCase):
    def test_bf16_round_to_nearest_even(self):
        x = np.array([1.0, 1.00390625, 1.01171875, -2.5, 3.0e-5], dtype=np.float32)
        b = P.to_bf16(x)
        self.assertEqual(P.from_bf16(b)[0], 1.0)
        self.assertEqual(P.from_bf16(b)[1], 1.0)            # tie to even
        self.assertEqual(P.from_bf16(b)[2], 1.015625)       # tie to even, upward
        self.assertTrue(P.is_bf16_exact(P.from_bf16(b)))

    def test_mxfp4_grid_is_exact(self):
        rng = np.random.default_rng(1)
        rows = []
        for e in (-5, 0, 3):
            codes = rng.integers(0, 8, size=(4, 32))
            vals = P.E2M1[codes] * np.where(rng.integers(0, 2, size=(4, 32)) == 1, -1, 1) * 2.0 ** e
            vals[:, 0] = 6.0 * 2.0 ** e                      # pins the scale to 2^e
            rows.append(vals.astype(np.float32))
        x = np.concatenate(rows)
        qs, sc = P.mxfp4(x)
        self.assertEqual(qs.shape, (12, 16))
        self.assertEqual(sc.shape, (12, 1))
        np.testing.assert_array_equal(P.mxfp4_decode(qs, sc), x)

    def test_mxfp4_nibble_order_and_scale_byte(self):
        x = np.zeros((1, 32), dtype=np.float32)
        x[0, 0], x[0, 1], x[0, 2] = 1.0, -3.0, 6.0          # amax 6: scale 2^0
        qs, sc = P.mxfp4(x)
        self.assertEqual(int(sc[0, 0]), 127)
        self.assertEqual(int(qs[0, 0]), 0xD2)               # even element 1.0 = code 2 in the low nibble, -3.0 = 8 | 5 in the high
        self.assertEqual(int(qs[0, 1]), 0x07)               # 6.0 = code 7, then 0.0

    def test_ggml_mxfp4_to_planar_exact(self):
        # Construct a 1x32 GGML MXFP4 block (17 bytes: [e, q0..q15] where lo=0..15, hi=16..31).
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 16, size=(2, 64), dtype=np.uint8)
        scales = np.array([[127, 129], [125, 128]], dtype=np.uint8)
        raw = np.empty((2, 2, 17), dtype=np.uint8)
        raw[:, :, 0] = scales
        c32 = codes.reshape(2, 2, 32)
        raw[:, :, 1:] = c32[:, :, :16] | (c32[:, :, 16:] << 4)
        qs, sc = P.ggml_mxfp4_to_planar(raw.reshape(-1), 2, 64)
        np.testing.assert_array_equal(sc, scales)
        got = P.mxfp4_decode(qs, sc)
        want_val = P.E2M1[codes & 7] * np.where(codes & 8, -1.0, 1.0).astype(np.float32)
        want = (want_val.reshape(2, 2, 32) * np.exp2(scales.astype(np.float32) - 127)[:, :, None]).reshape(2, 64)
        np.testing.assert_array_equal(got, want)

    def test_reorder_inverts_llama_cpp(self):
        rng = np.random.default_rng(2)
        w = rng.standard_normal((24 * 3 * 5, 7)).astype(np.float32)   # release order (head, update, row)
        fwd = w.reshape(24, 3, -1, 7).transpose(1, 0, 2, 3).reshape(w.shape)   # llama.cpp's _reorder_updates
        np.testing.assert_array_equal(P.reorder_updates(fwd, to_release=True), w)
        np.testing.assert_array_equal(P.reorder_updates(w, to_release=False), fwd)

    def test_stream_logits_recover(self):
        x = np.array([-9.0, -1.5, 0.0, 0.7, 4.0])
        p = 1 / (1 + np.exp(-x))
        np.testing.assert_allclose(P.logit(p.astype(np.float32)), x, atol=1e-4)
        np.testing.assert_allclose(P.logit(2 * p.astype(np.float32) / 2), x, atol=1e-4)

    def test_retention_recovers(self):
        x = np.array([-3.0, 0.5, 2.0])
        m = np.diag(1 - P.MAX_FORGET / (1 + np.exp(x)))                   # 1 - mf * sigmoid(-x)
        got = -P.logit(np.clip((1 - np.diag(m)) / P.MAX_FORGET, 1e-7, 1 - 1e-7))
        np.testing.assert_allclose(got, x, atol=1e-6)

    def test_planar_to_ggml_mxfp4_roundtrip(self):
        rng = np.random.default_rng(4)
        rows, cols = 3, 96
        codes = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        sc = rng.integers(0, 256, size=(rows, cols // 32), dtype=np.uint8)
        qs = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        planar = qs.tobytes() + sc.tobytes()
        raw = np.frombuffer(P.planar_to_ggml_mxfp4(planar, rows, cols), dtype=np.uint8)
        self.assertEqual(raw.size, rows * (cols // 32) * 17)
        back_qs, back_sc = P.ggml_mxfp4_to_planar(raw, rows, cols)
        np.testing.assert_array_equal(back_qs, qs)
        np.testing.assert_array_equal(back_sc, sc)

    def test_update_row_perm_matches_reorder_updates(self):
        rows = P.HOUSEHOLDER * P.HEADS * 5
        w = np.arange(rows * 2, dtype=np.float32).reshape(rows, 2)
        got = P.reorder_updates(w, to_release=True)
        np.testing.assert_array_equal(w[P.update_row_perm(rows)], got)


class Plan(unittest.TestCase):
    def test_sublayer_numbers(self):
        g = Fake([0, 0, 1, 0], [12288, 0, 0, 0], [0, 4096, 4096, 0])
        plan = P.block_plan(g)
        self.assertEqual(P.pattern_of(plan), "M-ME*EM")
        self.assertEqual([(b["mixer_layer"], b["ffn_layer"]) for b in plan], [(0, 1), (2, 3), (4, 5), (6, None)])

    def test_two_ffns_refused(self):
        with self.assertRaises(P.PackError):
            P.block_plan(Fake([0], [12288], [4096]))

    def test_native_mistral5_plan(self):
        class FakeNative:
            def __init__(self, pat, n_blk):
                self.m = {"general.architecture": "mistral5", "mistral5.hybrid_layer_pattern": pat, "mistral5.block_count": n_blk}
            def meta(self, k, d=None):
                return self.m.get(k, d)
        plan = P.block_plan(FakeNative("M-M*EME", 5))
        self.assertEqual(P.pattern_of(plan), "M-M*EME")
        self.assertEqual([(b["b"], b["ffn_b"], b["mixer_layer"], b["ffn_layer"]) for b in plan],
                         [(0, 1, 0, 1), (2, None, 2, None), (3, 3, 3, 4), (4, 4, 5, 6)])


if __name__ == "__main__":
    unittest.main()
