"""Amperite's converter tests: --as-stored and stacked EXL3 experts, on the twins in this folder."""
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASALT_CONVERT = HERE.parents[3] / "tools" / "convert"
sys.path.insert(0, str(BASALT_CONVERT.parent))
sys.path.insert(0, str(BASALT_CONVERT))
sys.path.insert(0, str(HERE))
# the twins first, so Basalt's test helpers below bind to them too
import checkpoint as C  # noqa: E402
import exl3 as X  # noqa: E402
import exl3_checkpoint as E  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import bf16, write_safetensors  # noqa: E402
from test_exl3_checkpoint import NE, NL, make  # noqa: E402

assert Path(C.__file__).parent == HERE and Path(E.__file__).parent == HERE and Path(S.__file__).parent == HERE


class AsStoredDrafterExpertTest(unittest.TestCase):
    """--as-stored keeps a drafter expert's block-FP8 codes: each F8_B128 block is its 128 x 128 block's scale and the
    codes as stored, so the blob decodes to the checkpoint's values exactly."""

    def mats(self, d: Path, codes):
        rng = np.random.default_rng(5)
        ents = []
        with open(d / "w.bin", "wb") as f:
            for rows, cols in ((256, 384), (256, 384), (384, 256)):
                c = codes(rng, rows, cols)
                sc = (rng.standard_normal((rows // 128, cols // 128)) * 1e-3).astype("<f4")
                at = f.tell()
                f.write(c.tobytes())
                f.write(sc.tobytes())
                ents.append((d / "w.bin", at, "F8_E4M3", (rows, cols), (d / "w.bin", at + c.size, "F32", sc.shape)))
        return ents

    def test_the_blob_decodes_to_the_checkpoint_values(self):
        def codes(rng, rows, cols):
            c = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
            return np.where((c & 0x7F) == 0x7F, c & 0xF0, c).astype(np.uint8)
        with tempfile.TemporaryDirectory() as t:
            ents = self.mats(Path(t), codes)
            blob = np.frombuffer(C._ck_mtp_f8b_job(tuple(ents)), np.uint8)
            off = 0
            for ent in ents:
                rows, cols = ent[3]
                n = rows * cols // 128 * 132
                blk = blob[off:off + n].reshape(rows, cols // 128, 132)
                off += n
                d = blk[..., :4].copy().view("<f4")[..., 0]
                got = (C.E4M3[blk[..., 4:]] * d[..., None]).reshape(rows, cols)
                np.testing.assert_array_equal(got, C._ck_mat(ent))
            self.assertEqual(off, blob.size)

    def test_a_nan_code_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            ents = self.mats(Path(t), lambda rng, rows, cols: np.full((rows, cols), 0x7F, np.uint8))
            self.assertIn("NaN", C._ck_mtp_f8b_job(tuple(ents)))


class AsStoredArchTest(unittest.TestCase):
    def test_bf16_head_embedding_and_conv_taps_are_kept(self):
        from as_stored import Qwen4ExpAsStored
        a = Qwen4ExpAsStored()
        self.assertTrue(a.dense_q8("output.weight", "BF16", 2048))
        self.assertTrue(a.dense_q8("token_embd.weight", "BF16", 2048))
        self.assertFalse(a.dense_q8("blk.0.ffn_gate_inp.weight", "BF16", 2048))
        raw = bf16(np.array([0.5, -1.25, 3.0, 0.0078125], np.float32))
        kind, data, _, rec = S.convert_tensor("blk.1.ple_conv1d.weight", "BF16", raw, False, a)
        self.assertEqual((kind, data, rec), ("4", raw.tobytes(), None))


class StackedExl3Test(unittest.TestCase):
    def test_stacked_experts_read_as_per_expert_ones(self):
        """One [n_expert, ...] tensor per layer, matrix and part, under a non-exl3 quant_method, gives the same blobs."""
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, multiprocessing.Pool(2) as pool:
            arrays = make(Path(a))
            t = {}
            for l in range(NL):
                for r in E.ROLES:
                    p = f"model.language_model.layers.{l}.mlp.experts."
                    for part, dt in (("trellis", "I16"), ("suh", "F16"), ("svh", "F16")):
                        x = np.stack([arrays[f"{p}{e}.{r}.{part}"] for e in range(NE)])
                        t[f"{p}{r}.{part}"] = (dt, x.shape, x.tobytes())
                    t[f"{p}{r}.mul1"] = ("I32", (), np.array(X.MUL1_MULT, dtype="<u4").tobytes())
            cfg = json.loads((Path(a) / "config.json").read_text())
            cfg["quantization_config"] = {"quant_method": "fp8"}
            (Path(b) / "config.json").write_text(json.dumps(cfg))
            write_safetensors(Path(b) / "model-00001-of-00001.safetensors", t)
            want, got = (E.Exl3Experts(E.Exl3Checkpoint(d)) for d in (a, b))
            self.assertEqual(got.layout_text(), want.layout_text())
            self.assertEqual(b"".join(got.chunks(pool, group=2)), b"".join(want.chunks(pool, group=2)))


if __name__ == "__main__":
    unittest.main()
