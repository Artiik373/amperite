"""Flash-Next, Qwen4-35B-A3B (and any architecture without its own entry)."""
from __future__ import annotations

import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# projections the verify windows read only quantized: a float source (Qwen4-35B-A3B's BF16) is written as Q8_0
DENSE_Q8 = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
            "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (name == "blk.1.ple_key.weight" and type_name in NATIVE_PLE_KEY)

    def dense_q8(self, name, type_name, ne0):
        return ne0 % 32 == 0 and type_name in ("BF16", "F16", "F32") and re.sub(r"^blk\.\d+\.", "", name) in DENSE_Q8

    def dropped_layers(self, kv):
        # the GGUF's next-n block (Qwen4-35B-A3B) is not a main layer; convert.py makes it the drafter
        n = int(kv.get("qwen4exp.block_count", 0))
        return list(range(n - int(kv.get("qwen4exp.nextn_predict_layers", 0)), n))

    def license(self, kv):
        """The model's license: Apache-2.0 when the GGUF says so, else the Qwen Community License with its full text
        (that license requires it in every copy)."""
        if str(kv.get("general.license", "")).lower() == "apache-2.0":
            lic = {"name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        stem = gguf_stem(first_gguf)
        qwen4 = re.match(r"(qwen4-\d+b-a\d+b)[-.](.+)$", stem, re.I)
        if qwen4:
            return f"{qwen4.group(1)} {qwen4.group(2)}"
        tag = re.search(r"flash-next[-.](.+)$", stem, re.I)
        # the quant comes from the file name; without a tag the name carries none rather than a guessed one
        return f"Qwen3.8-Flash-Next {tag.group(1)}" if tag else "Qwen3.8-Flash-Next"


register(Qwen4Exp())
