# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with either drafter on is bitwise identical to plain decoding. The DFlash 2 drafter with
  the pack's draft vocabulary proposes only the listed and context-row tokens: their scores are the whole head's, so only
  the drafts change, never what verify keeps; the same holds for the MTP drafter and for a list `--draft-vocab` gives
  (under exact verification: greedy text is identical, sampled text keeps its distribution but a seeded reply can
  differ; `--relaxed-drafting` gives no such guarantee). When a request starts from another slot's checkpoint, DFlash 2 leaves out the draft history that was not copied; a
  prompt chunk that commits only its tail moves that floor past the gap. One-slot serving keeps the usual draft window
  for checkpoint resumes and conversation restores.
- **MTP prompt K/V:** a prompt chunk that needs at least 64 of the drafter's cells computes their K/V in batched
  passes sized to the prompt workspace; a smaller chunk takes the drafter's own decode pass. Where MMQ is built and fits,
  the batched pass's input branches and K/V projections use the drafter's Q8_0 matrices through MMQ, where the drafter's
  own decode uses mmvq, so the cells are close to the decode's, not bitwise equal. The attention hyper-connection read uses the
  pack's E4M3 `hc_fp8` rows through the drafter's own FP8 read, which gives each token the same bits at any window
  width; a pack with BF16 hc matrices takes its BF16 read. Only the drafts depend on these cells: the target verifies
  every draft, so the output is unchanged.
- **Idle slot reuse:** with single-card INT8 KV and MTP batch drafting, a matching checkpoint can also supply the
  committed text that follows it from its idle slot. This requires the same next pick and a valid draft window. When
  the original suffix exceeds `--short-read`, the restore still starts at the checkpoint: replaying those rows in a
  batched prompt can round differently from the decode windows that produced the reply.
- **Prompt attention:** eight adjacent queries walk the union of their selected blocks once (FP16 MMAs, FP32
  accumulation) when that union holds at most 2,048 blocks; any other tile takes split-D per query, which sums in
  another order. A query's bits depend on its tile alone; `qsa_prompt_union_parity` bounds both kernels against FP64.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): from BF16, rounded against statistics of each expert's inputs (`--expert-stats`: weighted scales and GPTQ error feedback, the published pack), else per 16 values the scale of least squared error; or the checkpoint's own codes and scales for an NVFP4 checkpoint |
| Routed experts, Q4_U pack (`--experts-q4u`) | Affine uniform 4-bit per 256 values (fp16 scale and min, 133 B/256) in the 16-row `mma.m16n8k64` fragment layout, rounded once from BF16; decode and prompt read it directly with 12-bit 3-plane activations, CPU tier scalar rows; DFlash 2 projections Q4_U where their shapes fit |
| Routed experts, MXFP8 pack (`--experts-mxfp8`) | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values), rounded once from BF16, the scale bringing each block's largest magnitude within 448: 2.66% relative RMS against BF16 per matrix (Q8_0 0.56%, the published NVFP4 9.2%); a least-squared-error scale search gives the same codes. Decode reads them with bf16 activations, the prompt path with MXFP8 activations |
| Routed experts (STQ PAIR1, layout v8) | 16x16 Hadamard-128 rotated PAIR1 trellis tiles (types 192..212, 1.50 to 4.00 bpw): fp32 activations with fp16x2 codebook decode and fp32 accumulation on GPU (`exl3_expert_grouped_v8_dev`), Hadamard-128 rotated integer activations on CPU, fp16 dequant and fp16 GEMM on prompt |
| Routed experts (GGUF packs) | GGUF blocks kept as stored (e.g. `IQ4_XS` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0`): `q8_1` activations on the GPU grouped and device-planned decode tail kernels (`Q4_K` down covered on the tail at `2048 x 512`), fused int8 v2 prompt kernels (`IQ2`..`IQ4_XS`, `Q4_K`, `Q8_0` gate/up and `Q2_0`, `IQ4_NL`, `Q4_K`, `Q8_0` down) or MMQ, and `ggml` dot products on the CPU tier |
| Dense projections (attention, GDN, QSA, shared expert), indexer q and k | int8 rows, one FP32 scale per row (amax / 127), the only copy of the layers' attention, GDN and shared-expert projections (`--dense-i8 only`); a pack built without it holds Q6_K or Q8_0. The prompt path runs Q8_0 on the int8 tensor cores, its 16-bit activations rounded per 32 values (amax / 127), and Q6_K as FP16 products |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connections | int8 copy, one fp16 scale per 32 inputs (`hc8`) |
| n-gram table (PLE) | Q8_0 |
| Output head, token embedding | Q8_0 |
| MTP drafter | Q8_0 and BF16 dense; Q2_0 experts |
| DFlash 2 drafter | q, k, v, o, gate, up, down NVFP4 (rounded at load from their Q8_0), or Q4_U on a `--drafter-q4u` pack where their shapes fit; fc and convolutions Q8_0; selector BF16 (drafts only: the target verifies every draft; the VRAM freed can move expert and KV placement) |
| KV cache | fp16 (default), int8, or nvfp4 (rotated by a FWHT-256, then E2M1 codes with an E4M3 scale per 16 values; [KV cache](#kv-cache)); `k8v4` and `k8v5` are accepted and not measured on this model |

## Quality against BF16

### Expert rounding

The reference is the BF16 model in vLLM, teacher-forced over the [quality suite](quality-suite.md)'s conversations (here the chat and
multilingual sets and 20 code conversations, 139,711 assistant rows): its top-K log-probabilities at every assistant row. The packs
score through the decode path on the RTX 5090, `--ple-io ram`. They differ only in how the routed experts are rounded and in the
n-gram table's format; their dense projections are Q6_K or Q8_0, where the published pack holds int8 rows.

| Experts | n-gram table | KLD mean | Top-1 | chat KLD | multi KLD | code KLD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model Optimizer's rule (scale amax / 6) | Q8_0 | 0.1191 | 90.87% | 0.1230 | 0.1488 | 0.0197 |
| least-squares scales | Q8_0 | 0.1037 | 91.43% | 0.1074 | 0.1288 | 0.0178 |
| weighted scales | Q8_0 | 0.1016 | 91.56% | 0.1055 | 0.1255 | 0.0171 |
| weighted scales | IQ4_NL | 0.1029 | 91.56% | 0.1064 | 0.1281 | 0.0176 |
| error feedback (gate and up: the layer's input correlation, down: the expert's own) | IQ4_NL | 0.0966 | 91.86% | 0.0980 | 0.1256 | 0.0157 |

Paired against the first row, error feedback lowers KLD by 0.0225 ± 0.0013 and raises top-1 by 0.99 ± 0.08 points. The last row is
the published pack's expert rounding and table format. The calibration conversations come from smoltalk (chat), aya_dataset (its
non-English rows) and self-oss-instruct-sc2 (code), none of them a quality-suite source.

### The published pack, every kind

The published pack over the whole quality suite (417 conversations, 205,459 assistant rows), same reference, `--kv int8`,
`--ple-io ram`:

| Kind | Rows | KLD mean | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| chat | 92,124 | 0.0970 ± 0.0055 | 91.44 ± 0.36% | 1.0661 |
| multilingual | 33,823 | 0.1273 ± 0.0089 | 91.18 ± 0.47% | 1.0834 |
| code | 59,558 | 0.0144 ± 0.0008 | 97.63 ± 0.11% | 1.0087 |
| reasoning | 10,732 | 0.0188 ± 0.0016 | 97.76 ± 0.18% | 1.0090 |
| tools | 5,211 | 0.0525 ± 0.0039 | 96.60 ± 0.27% | 1.0235 |
| long | 4,011 | 0.0590 ± 0.0027 | 94.54 ± 0.19% | 1.0404 |
| all | 205,459 | 0.0721 ± 0.0037 | 93.71 ± 0.25% | 1.0473 |

### 8-bit packs on one ruler

Unsloth quotes KLD 0.0171 for its UD-Q8_K_XL GGUF of this model, as the mean over its own evaluation sets against a reference
of its own. The same file scored by llama.cpp over the quality suite (each conversation's prompt and assistant turns read in
ubatches of 2,048, `--kv f16`, experts and n-gram table in host memory, RTX 5060 Ti) lands where the 8-bit Basalt packs do, so
the difference to the quoted figure is the method, not the weights. Basalt packs as in the table above (`--kv int8`,
`--ple-io ram`, RTX 5090):

| Pack | Routed experts | Dense projections | Hyper-connections | Output head | KLD mean | Top-1 |
| --- | --- | --- | --- | --- | ---: | ---: |
| Unsloth UD-Q8_K_XL (llama.cpp) | Q8_0 | BF16 | BF16 up, Q8_0 down | Q8_0 | 0.0330 ± 0.0019 | 95.78 ± 0.17% |
| Basalt Q8_0 dense | Q8_0 | Q8_0 | int8, an fp16 scale per 32 values | int8 rows | 0.0345 ± 0.0018 | 95.69 ± 0.17% |
| Basalt int8-row dense | Q8_0 | int8 rows | E4M3 rows | int8 rows | 0.0401 ± 0.0021 | 95.27% |
| Basalt MXFP8 experts, Q8_0 dense | MXFP8 | Q8_0 | int8, an fp16 scale per 32 values | int8 rows | 0.0390 ± 0.0020 | 95.37 ± 0.19% |

The last row is the 8-bit pack `convert.py --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8` builds (docs/model-file/qwen4-35b-a3b.md);
paired on the same rows against the Q8_0-expert pack above it, the MXFP8 experts cost KLD +0.0046 ± 0.0004 (chat +0.0065,
multilingual +0.0069, tools +0.0087 ± 0.0036, code +0.0009), in exchange for a prompt read about 16% faster than the Q8_0-expert pack's (21.3K against 18.4K tokens/s at 32,768 tokens, RTX 5090).

Paired on the same rows, int8 rows against Q8_0 blocks for the dense projections alone cost KLD +0.0035 ± 0.0004; the output head
as int8 rows against Q8_0 +0.0001 ± 0.0002; E4M3 hyper-connections against int8 blocks about +0.002. The suite weighs chat and
multilingual turns heavily (their KLD runs four to eight times that of code), which is most of the distance to a figure taken
over another mix of text.

### Activations

Decode windows feed the experts on a card 16-bit activations (the tensor-core tiles, the main card's and a peer's), and the
experts the CPU computes 8-bit activations (q8_1, one scale per 32 values), as does the main card's share beside a peer or a
layer split while experts spill: the two measure the same over the whole suite (KLD 0.0713 with 8-bit, 0.0708 with 16-bit,
top-1 about 93.65% for both). Quantizing them to FP4 as well (W4A4, calibrated per-layer scales)
raised KLD over the whole suite from 0.0718 to 0.1074 and lowered top-1 from 93.62% to 92.08%, most of it on chat and
multilingual, so decode keeps A16. Prompt reads of 1,024 tokens or more run the experts as FP4 products, which costs nothing
measurable on the short kinds; on the long conversations' prompt reads it is KLD 0.0611 against 0.0537 with 16-bit
activations, at about twice the prompt-read speed.

### KV cache

`--kv int8` against `--kv fp16` on the same pack, paired over the chat (every third conversation) and multilingual sets: KLD
+0.0016 ± 0.0012 on chat and +0.0006 ± 0.0015 on multilingual, top-1 +0.05 ± 0.11 and +0.08 ± 0.11 points. The multilingual gap to
BF16 comes from the NVFP4 weights, not the cache.

`--kv nvfp4` against `--kv int8` on one pack converted from RadixArk's NVFP4 checkpoint before the published pack's format
(Q6_K and Q8_0 dense projections), over the quality suite's `qwen4-35b-a3b/` reference in
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) (410 conversations of up to 5,120 tokens,
201,448 assistant rows), through the decode path with each conversation's prompt read by the prompt path, RTX PRO 4500 Blackwell
at 200 W, all experts in VRAM:

| `--kv` | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8 | 0.0773 ± 0.0039 | 0.00045 | 1.265 | 93.24 ± 0.26% | 1.0531 ± 0.0029 |
| nvfp4 | 0.0836 ± 0.0043 | 0.00051 | 1.354 | 93.02 ± 0.27% | 1.0593 ± 0.0032 |

Paired on the same rows, nvfp4 costs KLD +0.0063 ± 0.0005 and top-1 -0.23 ± 0.04 points against int8: the price of its
half-size cache. nvfp4 is opt-in for that reason. On quality suite v2 with the published pack the price against int8 is about +0.004 to +0.008 KLD (int8 is nearly free there); its speed is in the [guide](../models/qwen4-35b-a3b.md#kv-cache-formats).

### Published pack: INT8, NVFP4 and K8V5

The published `Qwen4-35B-A3B-NVFP4.basalt` pack, scored against the `Qwen/Qwen4-35B-A3B` BF16 assistant reference
`ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`):
410 conversations, 201,448 assistant rows, and a 5,120-token context on an RTX 5090 at 475 W. Seven conversations longer
than the context limit were skipped. All experts fit in VRAM. This is the release build at `403d679576`; scoring used the
decode path with prompt-path reads, assistant rows only, 2,000 conversation-bootstrap resamples, and `--spec 0`.

| `--kv` | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8 | 0.07141 ± 0.00381 | 0.000409 | 1.188 | 93.66 ± 0.26% | 1.0468 ± 0.0027 |
| nvfp4 | 0.07862 ± 0.00408 | 0.000466 | 1.286 | 93.38 ± 0.26% | 1.0544 ± 0.0030 |
| k8v5 | 0.07165 ± 0.00378 | 0.000416 | 1.194 | 93.62 ± 0.25% | 1.0475 ± 0.0028 |

INT8 and K8V5 have nearly identical point scores here; NVFP4's mean is 0.00720 higher than INT8's. The per-mode error bars
are marginal conversation-bootstrap errors, not a paired interval for the difference. The engine scores the
reference's top 256 ids plus a leftover bucket; ids missing from a test row's top 256 use that row's lowest listed log-probability
as a bound (3,673,475 missing ids for INT8, 3,834,857 for NVFP4, and 3,682,961 for K8V5).

The three exact commands were:

```sh
bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt --quality /mnt/storage/kld/qwen4-35b/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 5120 --quality-boot 2000 --logs /mnt/storage/kld/qwen4-kv-20261209/int8-rerun -o json -- --kv int8 --spec 0 --max-context 5120
bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt --quality /mnt/storage/kld/qwen4-35b/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 5120 --quality-boot 2000 --logs /mnt/storage/kld/qwen4-kv-20261209/nvfp4 -o json -- --kv nvfp4 --spec 0 --max-context 5120
bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt --quality /mnt/storage/kld/qwen4-35b/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 5120 --quality-boot 2000 --logs /mnt/storage/kld/qwen4-kv-20261209/k8v5 -o json -- --kv k8v5 --spec 0 --max-context 5120
```

The pack SHA-256 is `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371`; the raw logs and per-row output remain under `/mnt/storage/kld/qwen4-kv-20261209/` on the measurement machine.

### Written conversations in transformers

Teacher-forced over 28 written conversations (chat, code and reasoning turns, thinking off, rendered with Qwen's encoder), the
reference being the BF16 model in transformers, `--kv fp16`, RTX 5090 alone. These packs hold Model Optimizer's rule experts
and Q8_0 n-gram tables.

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

## Q4_U pack

`--experts-q4u 0-39` with `--drafter-q4u` packs the routed experts and the DFlash 2 projections as Q4_U (type 50):
each 256-value block is an affine 4-bit grid (`d * q - min`, `q` 0..15) with fp16 `d` and `min`, 133 bytes per 256
weights, stored in the 16-row `mma.m16n8k64` fragment layout. The block range is the better of least-squares refinement
from the exact min/max and from a 2.8-sigma clipped range. Dense projections, n-gram table, head, vision tower and MTP
drafter are the converter's usual formats.

Decode and the `sm_86` prompt path read the Q4_U weights directly with 12-bit 3-plane activations on
`mma.m16n8k64.s4.{s4|u4}`: decode groups up to eight routed entries per expert task from float rows, the prompt path
batches up to 64 experts' FP16 rows (gate/up with SwiGLU and down in one call). Q4_U runs on one GPU only; peer and
layer-split starts are refused. Greedy output is identical across the Q4_U drafter and window configurations and matches
the earlier Q4_U dequant-to-FP16 prompt path; the full quality suite (KLD against BF16) has not been run yet.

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

## EXL3 pack on an RTX 5080 (upstream)

The [EXL3 pack](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack) at 6.08 bpw on an RTX 5080 16 GB (power limit 396 W),
by BASE. KLD is the [wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, against Unsloth's Q8_0 GGUF, whose own n-gram table
is the GGUF route's; the EXL3 rounding is the same in both, so the difference is the n-gram table. The ± is the 95% interval
over the chunks.

| BASE | Pack | n-gram table | KLD, drafting off / DFlash 2 | Same top-1, drafting off / DFlash 2 |
|---|---|---|---|---|
| Published pack | 39.0 GiB | IQ4_NL, 10.7 GiB | 0.0360 ± 0.0023 / 0.0357 ± 0.0021 | 92.30% / 92.17% |
| Q8_0 pack from the GGUF | 48.6 GiB | Q8_0, 20.3 GiB | 0.0321 ± 0.0021 / 0.0314 ± 0.0018 | 92.50% / 92.84% |

Paired over the same chunks, the IQ4_NL table adds 0.0040 ± 0.0013 KLD with drafting off. Decode without drafting is the same:
180 and 179 tok/s from a short prompt, 162 and 162 after 126K tokens. With DFlash 2 the Q8_0 table's drafts are accepted more
often (70% against 66%): 252 against 242 tok/s from a short prompt; after 126K tokens the two are 205-209 tok/s, within
run-to-run noise. Decode is 800 tokens at temperature 0, two
runs of each pack in ABBA order on one build, with the same expert placement.

### STQ packs

STQ packs are opt-in and cost KLD and top-1 accuracy against the published NVFP4 pack in exchange for a smaller routed-expert VRAM footprint. Community [STQ-Trellis `v8` packs](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) keep the published pack's non-expert weights (`dense_i8`, `head_i8`, `hc_fp8`, `IQ4_NL` PLE, DFlash 2, MTP) and quantize routed experts per expert directly from BF16 in the PAIR1 format (1.50 to 4.00 bpw) on a single GPU. Measured over the whole [quality suite](quality-suite.md) (`417` conversations, `205,459` assistant rows, same BF16 reference in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2), `--quality-max-context 36864`, `--kv int8`, `--ple-io ram`, single RTX 5070 Ti 16 GB at 300 W):

| Pack | Avg bpw | Experts | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published `NVFP4` pack (above) | ~4.5 | 16.88 GiB | 0.0721 ± 0.0037 | — | — | 93.71 ± 0.25% | 1.0473 |
| `Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt` | 2.999 | 11.39 GiB | 0.1330 ± 0.0065 | 0.0009 | 2.120 | 91.22 ± 0.33% | 1.1190 ± 0.0064 |
| `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` | 2.750 | 10.46 GiB | 0.1707 ± 0.0084 | 0.0014 | 2.668 | 90.00 ± 0.38% | 1.1656 ± 0.0088 |
| `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` | 2.500 | 9.52 GiB | 0.2118 ± 0.0103 | 0.0018 | 3.202 | 88.78 ± 0.42% | 1.2210 ± 0.0119 |

### Native GGUF `UD-IQ4_XS` (fused int8 v2 prefill and `Q4_K` decode tail)

Scored over the full [quality suite](quality-suite.md) (`417` conversations, `205,459` assistant rows, `--max-context 36864`, all experts resident, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing the fused int8 v2 prompt path and `Q4_K` device-planned decode tail against the MMQ prompt path and host-planned tail on the same `UD-IQ4_XS` pack (`IQ4_XS` gate/up, `Q4_K` down across all 40 layers):

| Path | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| MMQ prefill + grouped decode | all 417 convs (205,459 rows) | 0.06702 ± 0.00357 | 93.85 ± 0.25% | 1.04326 ± 0.00253 |
| Fused int8 v2 prefill + `Q4_K` tail | all 417 convs (205,459 rows) | 0.06706 ± 0.00357 | 93.85 ± 0.25% | 1.04337 ± 0.00253 |
| MMQ prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05056 ± 0.00426 | 94.71 ± 0.28% | 1.02763 ± 0.00416 |
| Fused int8 v2 prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05258 ± 0.00403 | 94.47 ± 0.24% | — |

Paired on the same rows, fused int8 v2 against MMQ is `dKLD +0.000039 ± 0.000032` and `dtop-1 -0.005 ± 0.004` points over all 417 conversations (`+0.0020 ± 0.0013` KLD and `-0.25 ± 0.18` points on the 7 long-prompt conversations, 3 lower and 4 higher, within 95% CI); the 410 shorter conversations match identically.
