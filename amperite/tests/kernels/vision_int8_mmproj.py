#!/usr/bin/env python3
"""The two projectors vision_int8_parity compares, at the real tower's widths and two layers: the same weights as int8
rows with power-of-two row scales and as the bf16 values they stand for.

    python3 amperite/tests/kernels/vision_int8_mmproj.py OUT_DIR
"""
import json
import pathlib
import sys

import numpy as np

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[3] / "tools" / "convert"),
                str(pathlib.Path(__file__).resolve().parents[3] / "tools")]
import checkpoint_qwen35 as Q35  # noqa: E402

E, F, P, DEPTH = 1152, 4304, 2048, 2
MATRICES = {"attn.qkv.weight": (3 * E, E), "attn.proj.weight": (E, E), "mlp.linear_fc1.weight": (F, E),
            "mlp.linear_fc2.weight": (E, F), "merger.linear_fc1.weight": (4 * E, 4 * E),
            "merger.linear_fc2.weight": (P, 4 * E)}


class Weights:
    def __init__(self, d: pathlib.Path, int8: bool):
        self.dir, self.int8, self.cache = d, int8, {}
        self.config = {"vision_config": {
            "model_type": Q35.VISION_TYPES[-1] if isinstance(Q35.VISION_TYPES, (tuple, list)) else next(iter(Q35.VISION_TYPES)), "out_hidden_size": P, "patch_size": 16, "hidden_size": E, "intermediate_size": F,
            "depth": DEPTH, "num_heads": 16, "spatial_merge_size": 2, "hidden_act": "gelu_pytorch_tanh",
            "temporal_patch_size": 2}}
        if int8:
            self.int8_rows = self._rows

    def _make(self, name):
        rng = np.random.default_rng(int.from_bytes(name.encode()[-32:], "little") % (2**63))
        key = next((k for k in MATRICES if name.endswith(k)), None)
        if key:
            r, c = MATRICES[key]
            q = rng.integers(-127, 128, (r, c), np.int8)
            scale = np.ldexp(1.0, -rng.integers(12, 15, r)).astype(np.float16)
            return q, scale
        if name.endswith("patch_embed.proj.weight"):
            return rng.normal(0, 0.02, (E, 3, 2, 16, 16)).astype(np.float32)
        if name.endswith("pos_embed.weight"):
            return rng.normal(0, 0.1, (2304, E)).astype(np.float32)
        n = (3 * E if ".qkv." in name else F if "linear_fc1" in name and "blocks" in name else
             4 * E if "merger.linear_fc1" in name else P if "merger.linear_fc2" in name else E)
        if "norm" in name:
            return np.full(E, 1.0 if name.endswith("weight") else 0.0, np.float32)
        return rng.normal(0, 0.1, n).astype(np.float32)

    def values(self, name):
        v = self.cache.setdefault(name, self._make(name))
        return v[0].astype(np.float32) * v[1].astype(np.float32)[:, None] if isinstance(v, tuple) else v

    def _rows(self, name):
        v = self.cache.setdefault(name, self._make(name))
        return (v[0].tobytes(), v[1].tobytes(), list(v[0].shape)) if isinstance(v, tuple) else None


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    for int8, file in ((True, "int8.gguf"), (False, "bf16.gguf")):
        Q35.mmproj(Weights(out, int8), out / file, "vision-int8-parity")
