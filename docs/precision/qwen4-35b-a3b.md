# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with the MTP drafter on is bitwise identical to plain decoding.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): Model Optimizer's rule from BF16, or the checkpoint's own codes and scales for an NVFP4 checkpoint |
| Dense projections (attention, GDN, QSA, shared expert) | Q6_K or Q8_0 |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connections | int8 copy, one fp16 scale per 32 inputs (`hc8`) |
| n-gram table (PLE) | Q8_0 |
| Output head, token embedding | Q8_0 |
| MTP drafter | Q8_0 and BF16 dense; Q2_0 experts |
| DFlash 2 drafter | q, k, v, o, gate, up, down NVFP4 (rounded at load from their Q8_0); fc and convolutions Q8_0; selector BF16 (drafts only: the target verifies every draft; the VRAM freed can move expert and KV placement) |
| KV cache | fp16 (default) or int8 |

## RedShift-6bpw as stored

`convert.py --exl3 DIR --as-stored` packs `Qwen4-35B-A3B-RedShift-6bpw` from its own files alone, every tensor in the
form it stores it ([GPU paths](ampere.md#qwen4exp-packs-kept-as-stored)). Quality and speed are not measured yet.

| Stage | Format |
| --- | --- |
| Routed experts | EXL3 mul1 as stored: gate and up K 5, down K 5 (K 6 on layers 22, 23, 26, 31, 38 and 39) |
| Dense projections, router, hyper-connections, GDN, QSA, indexer, shared expert, PLE key/value | BF16 as stored |
| Hyper-connections in decode | int8 copy (`hc8`) of the BF16 matrices, as for every pack |
| Norms, GDN state tensors | F32: the BF16 values widened; norms with the "+1" folded in, GDN A as -exp(A_log) in double rounded to F32 |
| PLE conv taps | BF16 as stored |
| n-gram table (PLE) | FP8 E4M3 codes as stored, one scale (BF16, widened to F32) |
| Output head, token embedding | BF16 as stored |
| MTP drafter | BF16 as stored; experts' E4M3 codes as stored in F8_B128 blocks with their FP32 block scale |
| Vision tower | BF16 matrices as stored; biases, norms and embeddings widened to F32 |
| DFlash 2 drafter | None in the checkpoint; `convert.py --drafter DIR --into PACK` adds one (Q8_0 projections); the drafter reads the BF16 head |
| Draft vocabulary | None (the checkpoint has none) |
| KV cache | fp16 (default) or int8 |

## Quality against BF16

The reference is the BF16 model in transformers, teacher-forced over 28 written conversations (chat, code and reasoning
turns, thinking off, rendered with Qwen's encoder): its top-K log-probabilities at every assistant row. The pack scores
through the decode path on the RTX 5090 alone, `--kv fp16`.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| From Qwen's BF16 checkpoint | 28, 12,383 | 0.0230 ± 0.0028 | 0.0033 | 0.260 | 95.19 ± 0.29% | 1.0015 |
| From RadixArk's NVFP4 checkpoint (calibrated expert scales) | 28, 12,383 | 0.0196 ± 0.0022 | 0.0027 | 0.223 | 95.69 ± 0.28% | 1.0009 |

Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)) converts to a pack that scores the
same as the BF16 route within the error bars: its experts are dequantized from block FP8 and rounded to NVFP4 once, so they
carry the FP8 release's rounding as well. Measured on one reference run against the BF16-route pack (the same 28 written
conversations, 12,975 scored rows): KLD 0.0235 ± 0.0022 vs 0.0235 ± 0.0029, top-1 95.13 ± 0.39% vs 95.36 ± 0.28%.

The two packs above differ only in their experts' codes and scales: RadixArk's calibrated scales are closer to BF16. These
conversations are written text read teacher-forced, not the model's own greedy turns, so their KLD runs higher than a
reference of model-written streams ([Qwen3.6-35B-A3B's](qwen36-35b-a3b.md#quality-against-bf16) is one); compare the rows
with each other, not with another model's page.

## MS experts

An `--experts-only` MS pack replaces only the routed experts on top of the BF16-route NVFP4 pack's spine, head, and
drafters: 6 layers at `MS_C3`, 23 at `MS_C4`, 10 at `MS_C5`, and 1 at `MS_C6` (layer 23), chosen by a 40-layer proxy
sensitivity scan under a 15.8 GiB expert budget (`15.72 GiB` vs NVFP4's `16.88 GiB`), coded on 2560 × 512 tokens
(50% balanced `calib_2m`, 50% `dl_dspine` rendered with Qwen4's chat template, `--hess-tau 256`).

Paired against the local BF16 reference (`--kv int8`, `--vram-reserve-mib 3000`, `T=3`, RTX 3090 at 350 W):

| Pack | Wiki2 (100 ch, 25,500 rows) KLD | Wiki2 top-1 | Wiki2 PPL (base 7.5344) | Chat (64 ch, 16,320 rows) KLD | Chat top-1 | Chat PPL (base 8.7176) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 (BF16 route) | 0.07315 | 89.11% | 7.5819 | 0.22988 | 88.33% | 8.8459 |
| MS (`15.72 GiB` experts) | 0.06356 | 89.65% | 7.5671 | 0.21175 | 89.01% | 9.0565 |

On one RTX 3090 at 350 W (`--kv k8v5 --spec 8 --drafter dflash2 --max-context 393216 --vram-reserve-mib 2600 --resident-experts`,
best of 3): MS keeps all 40 expert layers in VRAM (NVFP4 swaps experts per token) and measures `3,609` vs `3,642` t/s on
`pp16384`, `166.0` vs `173.8` t/s on `tg conv`, `312.3` vs `331.2` t/s on `tg struct`, and `144.9` vs `139.5` t/s on `tg prose`.

## EXL3 packs

Converted with `tools/convert/convert.py --exl3` on top of the NVFP4 pack's spine, drafters, and vision (`EXL3-24GB` uses `mcg` 4.00 bpw experts and the base `Q8_0` n-gram table; `EXL3-4.17bpw-h5-ng8` uses `mul1` experts and its 8-bpw `EXL3R_8` n-gram table). Paired against the local BF16 reference (`--kv int8 --vram-reserve-mib 3000`, `T=3`, RTX 3090):

| Pack | Wiki2 (100 ch) KLD | Wiki2 top-1 | Wiki2 PPL | Chat (64 ch) KLD | Chat top-1 | Chat PPL | CJK (64 ch) KLD | CJK top-1 | CJK PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 (BF16 route) | 0.07315 | 89.11% | 7.5819 | 0.22988 | 88.33% | 8.8459 | 0.08105 | 90.88% | 5.1540 |
| MSv4 | 0.05269 | 90.73% | 7.5327 | 0.20047 | 89.64% | 9.0031 | 0.06356 | 92.29% | 5.2476 |
| EXL3-24GB (`mcg`) | 0.05492 | 90.69% | 7.5631 | 0.19955 | 89.22% | 9.0164 | 0.06334 | 92.15% | 5.2176 |
| EXL3-4.17bpw-h5-ng8 (`mul1`) | 0.05657 | 90.05% | 7.5963 | 0.20251 | 89.13% | 9.0055 | 0.06625 | 92.03% | 5.1964 |
| SAGE-REXL3-3.89bpw (`EXL3_MIX`) | 0.07072 | 89.16% | 7.5722 | 0.21524 | 88.69% | 9.0226 | 0.07714 | 91.01% | 5.1985 |

Speed on one RTX 3090 at **280 W** (`basalt-bench -t conv,struct,prose -p 16384 --kv k8v5 --vram-reserve-mib 2600 --drafter dflash2 --spec 8 --seed 1`, single run):

| Pack | `pp16384` (t/s) | `tg conv` (t/s) | `tg struct` (t/s) | `tg prose` (t/s) |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 (BF16 route) | 3,007 | 158.2 | 292.6 | 118.0 |
| MSv4 | 2,951 | 127.6 | 107.7 (hit 8192 cap) | 116.7 |
| EXL3-24GB (`mcg`) | 2,551 | 122.1 | 247.0 | 106.1 |
| EXL3-4.17bpw-h5-ng8 (`mul1`) | 2,759 | 142.6 | 281.6 | 129.5 |
| SAGE-REXL3-3.89bpw (`EXL3_MIX`) | 2,595 | 136.5 | 256.7 | 117.9 |

![Qwen4-35B-A3B quality vs BF16](../assets/qwen4-kld-quality.svg)

![Qwen4-35B-A3B speed at 280 W](../assets/qwen4-speed-280w.svg)

Regenerate or revise both charts from `tools/plot_qwen4_benchmarks.py`.
