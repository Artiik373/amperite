# Mistral 5 Nano precision

Design: [amperite/docs/mistral5](../../amperite/docs/mistral5/README.md). Status and measured kernel/engine results:
[status](../../amperite/docs/mistral5/status.md).

## Weights

| Tensor | Stored | Engine reads |
|---|---|---|
| routed experts (legacy packs) | MXFP4 planar (E2M1, E8M0 per 32) | as stored on GPU TC and AVX2 CPU (AVX-VNNI W2 path for `T <= 2`) |
| routed experts (native-IQ packs) | raw GGUF IQ1/IQ2/IQ3 slices `[up | down]`, type per block | shared native IQ kernels (GPU `q8_1`, CPU `Q8_K` activations), `relu2_cap=16` |
| trunk, head, `mtp_linear`, MTP projections | BF16 or Q8_0 (release `qscale_weight` unused); native-IQ packs also raw IQ/Q8_0/K-quant slices | BF16 as stored, pure Q8_0 repacked to `q8_planes`, or raw GGUF slices kept as `MatW` segments (`iq_mmvq` decode with Q8_1 activations, `prefill::mmq` prompt, `bf16_linear_strided` for BF16 slices); no dense expansion to BF16 at load |
| embedding | BF16 or Q8_0 | host RAM, row-gathered and rounded to BF16 per token |
| norms, biases, router gate, conv, logits | BF16 / F32 | as stored (BF16 norms widened exactly to fp32 where needed) |

The release's reference fake-quantises the "FP8" projections to MXFP8 weights and quantises their activations to MXFP8 on
the fly. The engine does neither on BF16 packs (activations stay fp32, rounded to bf16 at the reference's points). On Q8_0
packs (such as `mistral5` MC-MXFP4-Q8_0 GGUFs), dense Q8_0 matrices stay in native Q8_0 without dequantising to BF16. On
native-IQ packs, IQ/Q8_0/BF16 dense slices stay raw (including mixed Q8_0+BF16 joined projections).

## Activations and accumulation

- Activations are fp32 on the device; bf16 rounding is applied at the reference's rounding points (wide-residual write
  and read, expert `w1` product, clamped value, square, weighted `w2` product, and linear outputs). Prompt parts store
  the wide-residual streams as bf16 bits (they are already bf16-rounded) and wide expert outputs as bf16 bits; both
  match the fp32-stored values bit for bit (`kernels_parity.cpp` checks the stream path).
- GDP state is fp32 `[24][64][128]`; the recurrence sums in fp32, the CPU reference in double.
- Indexer: `q` and `k` are quantised to E4M3 with a power-of-two scale, then scored via exact E4M3->FP16 conversion on
  FP16 Tensor Cores (`mma.m16n8k16`, fp32 accumulation). The conversion moves finite E4M3 sign/exponent/mantissa bits into
  FP16 fields and scales by 2^8, which is exact for every finite code (no software helper). Selection compacts the
  chosen radix prefix bucket into shared memory (up to 8192 keys) once its high bytes fix the threshold bucket, then
  outputs keys above the threshold plus the first equal keys by position; ties and ascending output order match the
  full-array radix select. Decode contexts from 65536 positions with at most 16 token rows use the same threshold
  through a multi-block count and fill (stream-ordered scratch, no cross-block spin barrier); it returns the same
  positions as the single-block selector.
- Sparse MQA: `Q*K^T` uses BF16 Tensor Cores (`mma.m16n8k16`, fp32 accumulation) and `P*V` accumulates in full fp32.
- KV cache: `bf16` (default) keeps K and V rounded to bf16. `int8` rounds each value to bf16, then stores
  `clamp(rint(x / s), -127, 127)` with `s = fp16(amax / 127)` per 64 channels. The attention kernel widens the K codes
  to bf16 (exact), runs `Q*K^T` per 64-channel group on the Tensor Cores and multiplies each group's fp32 sum by the
  key's `s`; V becomes `code * s` in fp32 (exact) for `P*V`. Against its CPU reference the kernel is within fp32
  rounding; the format's own error against the bf16 cache is checked by rms in `kernels_parity.cpp`.
- Router: sigmoid score, bias in score space, weights sum-normalised times 3.16.
- Draft confidence: the MTP head's greedy pick probability is `1 / sum_v exp(logit_v - logit_pick)` over the scored
  rows (the full vocabulary, or the draft vocabulary subset when `draft_head` is restricted; the subset probability only
  drives draft policy/verification choices and never changes main-model logits). The subset's argmax row is mapped back
  to its real token id.
- Logits are fp32.

## Forward

- BF16 packs: decode windows (`n <= 8`) use `bf16_gemv_fp32_mmvf_multi`/`pair` (fp32 accumulation), prompts (`n > 8`) use
  `bf16_linear` (BF16 Tensor Core `mma.m16n8k16`, fp32 accumulation).
- Q8_0 packs: decode windows (`n <= 8`) use `q8_quantize_sm86` + `q8_gemv_sm86` / `q8_gemv_sm86_segments` (in chunks of
  up to 4 tokens); prompts (`n > 8`) use `prefill::q8::gemm` / `gemm_segmented` (INT8 Tensor Core DP4A/IMMA, fp32
  accumulation).
- Native/mixed dense slices: decode windows (`n <= 8`) quantize activations to Q8_1 (`quantize_q8_1_rows`) and run raw
  IQ/K/Q8_0 slices through `iq_mmvq` (K-quant/IQ decode-once kernels; Q6_K through `native_mmvq`) and BF16 slices through
  `bf16_gemv_fp32_mmvf_multi` with strided output into joined part destinations; prompts (`n > 8`) use `prefill::mmq`
  (quantized segment according to its type, `quantize` + tensor-core `Context::run`) and `bf16_linear_strided` for BF16
  slices. Adjacent same-format slices are contiguous rows and issue as one product (the per-row sum order is the same as
  separate products). Against the double over ggml-dequantized rows, `mistral5_iq_test` measures RMS 5.1e-3..5.6e-3 for decode and
  prompt on IQ1_S/IQ1_M/IQ2_S/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/Q8_0/Q6_K at 3072 wide × 128 rows; output striding is
  bit-identical to a contiguous product with guarded cells intact.
- Trunk MoE blocks follow `shortcut_moe_pos1`: the shortcut read for the router and `routed_expert_down_proj` is taken
  from the block's input wide-residual streams before the mixer updates them. (MTP has no wide streams and reads the
  post-attention residual.)
- Decode windows and prompt chunks therefore use different summation orders for the same projection. The drafter (MTP)
  only proposes tokens; the main model verifies every draft token.

## Order of reduction

Kernel sums differ from the double references in order; parity tolerances are set per kernel in `kernels_parity.cpp`.
Window invariance (one pass of `T` tokens equals narrower passes) is checked bit for bit for GDP, attention, and experts.

- GPU routed experts (`experts.cu`): decode E2M1 codes to FP16 (`x << 9`, scaled by `2^-14`) and accumulate 32-weight
  units in fp32 before multiplying by the E8M0 block scale (`mx4_gemv_narrow_kernel` streaming register GEMV for
  `T <= 2`, `grouped_mma_kernel` FP16 Tensor Core `mma.m16n8k16` for `T >= 3`). Against the double reference, single
  experts match within 1 BF16 ULP; under 51x cancellation across 10 experts, relative error can reach `3.59e-2`
  (`kernels_parity.cpp` tolerance `4.0e-2`, `max_abs <= 2.0`). Narrow vs wide window difference is within
  `max_rel 4.35e-3` (`tol 1.0e-2`).
- CPU routed experts (`cpu_experts.cpp`): AVX2+FMA sums each 32-weight unit in fp32 before scaling (`max_rel 2.86e-5` vs
  `ref::expert_one` at `T=4`), with a `[7/6]` Pade `fast_tanh_pos` approximant (max abs error `< 1e-4` vs `std::tanh`,
  clamped at `4.97f`) and the same bf16 rounding points as GPU experts. On CPUs with AVX-VNNI, jobs of `T <= 2` run the
  W2 dot through `cpu_experts_vnni.cpp`: activations are int16 per 4-channel lane with fp32 lane scales and weights are
  decoded to int16 for `vpdpwssd`; W1 and `T >= 3` stay the exact AVX2 path. Against the double reference this gives
  `max_rel 7.2e-3` at `T=1` and `9.9e-3` at `T=2` (`max_abs 4.0`, one bf16 ULP at large values; `cpu_experts_test`
  tolerance `3e-2`), while `T=4` stays `2.86e-5`. Prompt parts route low-multiplicity misses (`<= 16` pairs) through the
  same CPU path and combine their compact partial sums in the GPU combine kernel; as in decode, a resident-vs-CPU
  placement or CPU path change can flip a greedy tie through the kernels' small order/rounding difference.
- GPU routed experts for native-IQ packs (`native_expert_grouped`, shared IQ kernels): weights stay in their GGUF IQ
  blocks; activations are `q8_1` (32-value blocks) and weights are decoded once per group; the gateless sub-warp
  kernels fuse up + squared clamped ReLU + `q8_1` (IQ types 16/17/18/19/21/22/29), stage the `q8_1` inputs and
  codebook tables in shared memory, and stage the tiled down path's activations; MXFP4 type 39 takes the fused
  half-warp kernel. The sub-warp kernels decode one weight row for a batch of up to 8 entries when a call averages at
  least 16 entries per group; the packed down kernel uses the same 8-entry width. All widths keep the generic path's
  calls and summation order and are bitwise equal to it at G=24 T=1/2/4/8/16/32. Prompt parts run native groups of
  32 pairs through the same kernels in batches of at most 3,200 entries; `experts_weight_bf16_scatter` applies each
  pair's routing weight and BF16 rounding into the shared bf16 output workspace (bitwise equal to the decode path's
  `experts_weight_bf16` + combine). Against the double over ggml-dequantised rows, GPU relative error is
  `5.7e-3` to `8.4e-3` and CPU (`Q8_K` activations) `9.1e-3` to `1.33e-2`; CPU-vs-GPU differs by `1.0e-2` to `1.46e-2`.
  CPU and GPU both process tokens without cross-token reduction dependence; placement on CPU vs GPU can therefore flip a
  rare greedy tie. Non-draft MTP feeds store the same K/V and indexer-key cache bytes as the full attention block, so
  speculative verification does not change main-model logits.
- Prompt parts keep every non-resident expert RAM-backed: adaptive cache eviction copies the cold blob from its VRAM slot
  to the promoted expert's host arena slot through a staging slot, so the CPU path never reads the file mapping after
  warm-up (the `resident experts:` line counts 0 mapped). Initial VRAM slots are filled by descending router bias per
  block (unless `--expert-profile` or the shipped profile ranks them; profile pairs are per-layer rankings, filled by
  bias order when incomplete and interleaved across layers); VRAM slots and RAM arena entries are compact per-expert
  aligned spans (the MTP block keeps its own larger size), and swaps check slot/arena capacity before committing, so
  placement changes can flip a rare greedy tie as the adaptive cache can. Prompt-part device buffers share the slot
  arena's tail: only the suffix the actual part layout overlaps is evicted to its host copies before a long prompt
  writes the part buffers; those occupants are restored with H2D copies (updating `dev_tabs`) before the next decode
  window and start with a promotion dwell. Prompt heat keeps the same EMA and drains up to 64 cold->hot swaps per
  decode window from a 2048-swap budget (ratio 1.15, no absolute margin) until the budget or candidates end; the EMA is
  not decayed during prompt drain so the same ranking carries across windows, and a batch never exceeds the 64 swap slots
  even when the MTP block also swaps. Evicted slots are copied GPU-to-host asynchronously; while that copy is in flight a
  routed evicted expert reads the file view, which stays mapped while swaps are enabled, then its arena copy takes over.
  Decode sees the full slot count and graph pointers stay stable; placement changes can flip a rare greedy tie as before.

## Packs from a GGUF

`amperite/sm86/tools/convert/mistral5_gguf_pack.py` supports two GGUF formats ([gguf-pack](../../amperite/docs/mistral5/gguf-pack.md)):

- `mistral5` (e.g. MC-MXFP4-Q8_0): native GGML MXFP4 experts are repacked bit-losslessly to planar MXFP4 (no
  dequant/requant); Q8_0 dense matrices, head, embedding, and MTP weights are carried directly as Q8_0; F32 norms, gates,
  convs, and wide-residual logits are BF16-exact and carried directly; `router_biases` stays F32.
- `nemochonk` (llama.cpp K-quant/IQ):
  - Default: dense weights dequantised to BF16, experts requantised to planar MXFP4 (relative RMSE ~0.07, a second
    quantization for IQ sources), wide-residual/`A_log` transforms inverted. No MTP section.
  - `--native-iq`: dense matrices keep raw source bytes/dtype (only GDP `(update,head)` row reorder copied losslessly
    and F32 vectors converted to BF16/F32 release values), experts keep raw `[up|down]` GGUF slices with per-block
    types/sizes, and `--attach-from PACK` copies MTP/vision sections (old planar MXFP4 `mtp0` blobs losslessly repacked
    to GGML MXFP4 type 39). The engine keeps dense slices raw and executes them natively; experts are not double
    quantized. For the 26.2 GiB IQ2_XXS source this gives a 29.5 GiB pack versus 57.3 GiB in the requantising path.

## Quality gate

Not yet scored with `basalt-bench --kld` against a BF16/release reference. `--kv int8` against `--kv bf16` is not yet
scored either; its error against the bf16 cache is checked in `kernels_parity.cpp` (`sparse_mqa_int8 vs bf16 cache`). Greedy decode parity between `--spec 0`,
`--spec 2`, and `--spec 4` and batched prefill coherence have been verified on the packed MC-MXFP4-Q8_0 model and the
native-IQ pack (`--spec 0` and `--spec 2` agree on 16 greedy tokens for a repeated-token prompt on RTX 3090; the two
speculative window plans slot experts differently, which can flip a rare tie on arbitrary token ids, as the placement
note above says).
