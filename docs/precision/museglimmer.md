# Muse Glimmer 1.5 precision

Where Muse Glimmer 1.5 rounds and how its output compares. Guide: [Muse Glimmer 1.5](../models/museglimmer.md). Pack:
[model file](../model-file/museglimmer.md).

## Summary

- **The weights are Meta's NVFP4 release, bit for bit.** The converter's verify step rebuilds every release tensor from
  the pack and compares bytes ([model file](../model-file/museglimmer.md#metas-bits-unchanged)).
- **Decode is A16:** every product takes the release's NVFP4 weights against bf16 activations. Teacher-forced on eight chat
  prompts, the engine's decode matches an fp32 reference of the same weights and activations to mean KLD 0.00007 (top-1
  99.6%; the misses are near-ties).
- **The prompt path runs W4A4 for the NVFP4 pack:** the MLP's activations rounded to NVFP4 with the release's static input
  scales (the release's recipe), the attention projections' with per-token scales; the embedding stays A16 and the prompt
  path runs no head. Reading the attention's projections in 4 bits costs 0.008 KLD on the rows after a prompt and reads a
  16K prompt about half again as fast ([guide](../models/museglimmer.md#arithmetic)). The local Q4_U pack on `sm_86` runs
  the different prompt path below.
- **Against the BF16 model** over quality suite v2 (`--kv int8`, decode): mean KLD 0.0493, top-1 93.09%
  ([below](#quality-suite)).
- **Greedy tokens do not depend on batching or drafting:** alone, in any slot and beside other slots, drafted or not, a
  request gives the same tokens; a split over several cards gives one card's.

## Q4_U packs on sm_86

The local Q4_U pack of Meta's uniform INT4 QAT weights (`museglimmer_q4u_pack.py`) keeps its Q4_U decode/verify kernels
(12-bit three-plane activations on `mma.m16n8k64.s4.{s4,u4}`) and uses this prompt path on Ampere:

- Attention projections stay per-row INT8 (`cublasGemmEx`, INT32 accumulation); the o projection's dequantization is
  fused into the post-attention residual RMSNorm. I8 prompt attention uses one chunked kernel for both kinds of layer
  once a chunk has at least 512 rows: 16-warp blocks for the 13 global layers from position 4096 on and 8-warp blocks
  for the 39 sliding-window layers. It prefetches the raw I8 codes into registers, decodes them into double-buffered
  fp16 stages with one barrier per tile, accumulates QK in FP16 (flushed to FP32 every 32 dimensions) and PV in FP16
  (flushed to FP32 every 128 tiles, 4096 keys).
- The MLP rounds the normed residual and the SwiGLU output to signed 4-bit values per 256-value block (`scale = amax / 7`,
  the block sum folded into the weight block's affine minimum) and runs `mma.m16n8k64.s4.s4` against the packed Q4_U
  weights, with SwiGLU fused into the up projection. Each block covers 128 weight rows by 128 tokens, staging the 16
  token groups per key block with double-buffered `cp.async`; RMSNorm inverse and activation quantization run in one
  kernel. This removes the per-chunk Q4_U-to-INT8 weight unpack for gate/up/down and writes FP32/SwiGLU outputs directly.

`museglimmer_q4u_prompt_parity` passes against a CPU double reference (`bf16 quant + gemm` rel `4.06e-8`, normed
`8.52e-8`, SwiGLU `1.68e-3` from BF16 output rounding) and checks the fused RMSNorm+quantization bit for bit against
the two-stage path; `museglimmer_attn_parity` covers chunked global and window ranges and ring wrap around a double
reference (relative rms `7.7e-5` to `8.9e-5`). Full BF16 quality for this Q4_U prompt path has not been measured yet.

## Weights

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Attention projections (q, gate, k, v stacked; o), MLP, embedding, head | NVFP4 planes (E2M1, an E4M3 scale per 16 values, the FP32 tensor scale) | the release's bytes, re-laid out losslessly |
| Norms | BF16 | as stored |
| The MLP's input scales | FP32 | as stored |

## Activations

The release trains the MLP's activations to NVFP4 (quantization-aware distillation) and serves the attention projections and
the head in BF16; it also allows W4A16 on hardware without NVFP4 activations. Both are measured here against the BF16 base
model ([meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)), fp32 on the CPU,
on eight chat-templated prompts (chat, code, a C bug fix, Spanish, Chinese, arithmetic, verse; 1,409 positions):

| NVFP4 weights with | mean KLD vs BF16 | median | p99 | top-1 vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| bf16 activations (A16) | 0.171 | 0.076 | 1.72 | 80.98% |
| MLP activations NVFP4, per-token scale (the training recipe) | 0.209 | 0.092 | 1.56 | 75.80% |
| MLP activations NVFP4, the release's static input scales (as ModelOpt runtimes serve it) | 0.209 | 0.092 | 1.52 | 78.28% |

A16 is closer to the base on every prompt. Decode runs A16; a prompt chunk runs the MLP with static-scale NVFP4 activations,
which reads long prompts at several times the A16 rate.

## The prompt path

Eight prompts: the first 101 tokens through the prompt path, then the next 601 rows scored by A16 decode (teacher-forced):

| Prompt path | vs A16: KLD / top-1 | vs MLP-NVFP4 static: KLD / top-1 | vs BF16: KLD / top-1 |
| --- | --- | --- | --- |
| MLP W4A4 (static scales), attention A16 | 0.0083 / 94.3% | 0.063 / 86.7% | 0.166 / 80.9% |
| MLP and attention W4A4 (per-token scales) | 0.0297 / 91.4% | 0.090 / 85.7% | 0.181 / 80.0% |

Rounding the attention's projections too moves the rows after the prompt three to four times as far.

## KV cache

`--kv fp16` (the default) keeps the keys and values in fp16; `int8` keeps signed 8-bit codes with an fp16 scale per 64
channels (272 bytes per position and layer against 512); `fp8` unit-scale E4M3; `nvfp4` stores the 13 global layers as Meta
publishes the cache (E2M1 codes, an E4M3 scale per 16 channels, 144 bytes) and keeps the window layers' rings fp16.
Eight prompts as above, against A16:

| `--kv` | mean KLD | top-1 |
| --- | ---: | ---: |
| fp16 | 0.0083 | 94.3% |
| int8 | 0.0098 | 94.5% |
| fp8 | 0.0168 | 93.3% |

## Quality suite

[Quality suite v2](quality-suite.md) against Meta's BF16 model (meta-models/Muse-Glimmer-1.5-30B; the BF16 model wrote the
conversations' assistant turns and its own reference), 417 conversations, 322,164 assistant rows, `--kv int8`, `--spec 0`,
each row scored through decode. Error bars are the conversation bootstrap's.

| | rows | mean KLD | top-1 |
| --- | ---: | ---: | ---: |
| chat | 176,421 | 0.0587 | 91.74% |
| code | 57,777 | 0.0267 | 96.15% |
| long | 7,007 | 0.0456 | 94.38% |
| multi | 55,328 | 0.0607 | 91.98% |
| reason | 17,720 | 0.0116 | 97.57% |
| tools | 7,911 | 0.0106 | 97.62% |
| all | 322,164 | 0.0493 +- 0.0012 | 93.09 +- 0.16% |

PPL ratio 1.071 +- 0.002. With `--kv nvfp4` the same rows score mean KLD 0.0538 +- 0.0013, top-1 92.74 +- 0.16%, PPL ratio
1.077 +- 0.002 (chat 0.0636 / 91.37%, code 0.0311 / 95.70%, long 0.0567 / 93.76%, multi 0.0648 / 91.64%, reason 0.0132 /
97.45%, tools 0.0119 / 97.78%). The reference is in the
[quality dataset](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main).
