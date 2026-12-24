# Precision

**Amperite:** the port's paths on Ampere (sm_86) and their validation state are in
[Ampere execution and validation](ampere.md).

Amperite's own measurements are in the [README](../../README.md#measured-on-ampere). The pages below describe upstream
Basalt on Blackwell; their setup and numbers are not Amperite results.

Each model has one page for what it computes in and what each rounding costs. The method is shared: the
[quality suite](quality-suite.md).

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Flash-Next EXL3 packs](exl3.md): the expert format, kernel parity, and measured quality and speed.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) (Amperite): the pack's roundings, the kernels at its shape, KLD against llama.cpp.
- [Calibrated NVFP4 packs](calibrated-nvfp4.md): routed experts rounded against their inputs' statistics (weighted scales, GPTQ error
  feedback, on the GPU), how to build one, and what it buys Qwen4-35B-A3B.
- [Qwen3.8-27B](qwen38-27b.md): the dense stack's roundings and quality against its BF16 reference.
- [Hy4-flash](hy4-flash.md): weights, stages, the attention caches, drafting, quality against its BF16 reference and the lossy
  routing flags.
- [Inkling 2 Mini](inkling2.md): weights, stages, the attention caches and quality against its reference (the release with
  its experts dequantized to BF16, not a true BF16 model).
- [ERNIE-5.5-Flash](ernie55.md): weights, stages, the HCA/MLA-DSA attention caches, drafting and the lossy routing flags.
- [Mistral 5 Nano](mistral5.md): the pack's per-part formats (the release's MXFP4 experts bit for bit, MXFP8 projections), the prompt and
  decode roundings, the image encoder against a float32 reference, and quality against the vLLM BF16 reference by kind.
- [Muse Glimmer 1.5](museglimmer.md): NVFP4 and dense STQ (`PAIR1`) weights, decode and prompt roundings, KV caches, and quality against its BF16 reference.
- [GLM-5.3-Flash](../models/glm-5-3-flash.md): what it computes in and what each rounding costs, in its guide rather than a page of
  its own - quality against the BF16 base, the engine measured against llama.cpp reading the same IQ1_S bytes, and the tensor audit of
  the pack beside both ([parity](../models/glm-5-3-flash.md#parity), [against the BF16
  reference](../models/glm-5-3-flash.md#against-the-bf16-reference)).
- [How quality is measured](quality.md): the suite in brief, the lossy routing flags, greedy identity and wikitext KLD
  (its BF16 bases and reproduction commands).
- [Quality suite](quality-suite.md): the quality measure. A stored BF16 reference on chat conversations, scored by KLD, top-1
  and PPL ratio with conversation-bootstrap error bars, paired A/B and a smoke slice.
- [Mistral 5 Nano](mistral5.md): the wide residual, GDP, DSA indexer and MXFP4 expert roundings, and what the BF16 and qscale weights mean for quality.
