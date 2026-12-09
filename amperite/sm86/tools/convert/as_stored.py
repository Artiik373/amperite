"""Amperite: the qwen4exp conversion rules of `convert.py --exl3 DIR --as-stored`."""
from __future__ import annotations

from arch.qwen4exp import FORM, Qwen4Exp


class Qwen4ExpAsStored(Qwen4Exp):
    """A pack of a BF16-cored checkpoint with every tensor as stored: the conv taps BF16, and the head and the embedding
    BF16 in `gguf` only (the engine reads both from there)."""
    form_table = {**FORM, "ple_conv1d.weight": "BF16"}

    def dense_q8(self, name, type_name, ne0):
        return super().dense_q8(name, type_name, ne0) or (name in ("output.weight", "token_embd.weight")
                                                          and type_name == "BF16")
