# Mistral 5 Nano precision

Design: [amperite/docs/mistral5](../../amperite/docs/mistral5/README.md). Status and measured kernel/engine results:
[status](../../amperite/docs/mistral5/status.md).

## Weights

| Tensor | Stored | Engine reads |
|---|---|---|
| routed experts | MXFP4 planar (E2M1, E8M0 per 32) | as stored on GPU TC and AVX2 CPU |
| trunk, head, `mtp_linear`, MTP projections | BF16 or Q8_0 (release `qscale_weight` unused) | BF16 as stored, or Q8_0 repacked to `q8_planes` at load |
| embedding | BF16 or Q8_0 | host RAM, row-gathered and rounded to BF16 per token |
| norms, biases, router gate, conv, logits | BF16 / F32 | as stored (BF16 norms widened exactly to fp32 where needed) |

The release's reference fake-quantises the "FP8" projections to MXFP8 weights and quantises their activations to MXFP8 on
the fly. The engine does neither on BF16 packs (activations stay fp32, rounded to bf16 at the reference's points). On Q8_0
packs (such as `mistral5` MC-MXFP4-Q8_0 GGUFs), dense matrices stay in native Q8_0 without dequantising to BF16.

## Activations and accumulation

- Activations are fp32 on the device; bf16 rounding is applied at the reference's rounding points (wide-residual write
  and read, expert `w1` product, clamped value, square, weighted `w2` product, and linear outputs).
- GDP state is fp32 `[24][64][128]`; the recurrence sums in fp32, the CPU reference in double.
- Indexer: `q` and `k` are quantised to E4M3 with a power-of-two scale, then scored via exact E4M3->FP16 conversion on
  FP16 Tensor Cores (`mma.m16n8k16`, fp32 accumulation).
- Sparse MQA: `Q*K^T` uses BF16 Tensor Cores (`mma.m16n8k16`, fp32 accumulation) and `P*V` accumulates in full fp32.
- KV cache: `bf16` (default) keeps K and V rounded to bf16. `int8` rounds each value to bf16, then stores
  `clamp(rint(x / s), -127, 127)` with `s = fp16(amax / 127)` per 64 channels. The attention kernel widens K to
  `bf16(code * s)` for the `Q*K^T` Tensor Core product and V to `code * s` in fp32 (exact) for `P*V`.
- Router: sigmoid score, bias in score space, weights sum-normalised times 3.16.
- Logits are fp32.

## Forward

- BF16 packs: decode windows (`n <= 8`) use `bf16_gemv_fp32_mmvf_multi`/`pair` (fp32 accumulation), prompts (`n > 8`) use
  `bf16_linear` (BF16 Tensor Core `mma.m16n8k16`, fp32 accumulation).
- Q8_0 packs: decode windows (`n <= 8`) use `native_quantize_q8_1` + `native_q8_planes_mmvq` / `mmvq_segments`; prompts
  (`n > 8`) use `prefill::q8::gemm` / `gemm_segmented` (INT8 Tensor Core DP4A/IMMA, fp32 accumulation).
- Decode windows and prompt chunks therefore use different summation orders for the same projection. The drafter (MTP)
  only proposes tokens; the main model verifies every draft token.

## Order of reduction

Kernel sums differ from the double references in order; parity tolerances are set per kernel in `kernels_parity.cpp`.
Window invariance (one pass of `T` tokens equals narrower passes) is checked bit for bit for GDP, attention, and experts.

- GPU routed experts (`experts.cu`): decode E2M1 codes to FP16 (`x << 9`, scaled by `2^-14`) and accumulate 32-weight
  units on FP16 Tensor Cores (`mma.m16n8k16`, fp32 accumulation) before multiplying by the E8M0 block scale. Against the
  double reference, single experts match within 1 BF16 ULP; under 51x cancellation across 10 experts, relative error can
  reach `3.59e-2` (`kernels_parity.cpp` tolerance `4.0e-2`, `max_abs <= 2.0`).
- CPU routed experts (`cpu_experts.cpp`): AVX2+FMA sums each 32-weight unit in fp32 before scaling (`max_rel 4.94e-5` vs
  `ref::expert_one`), with the exact same bf16 rounding points as GPU experts.

## Packs from a GGUF

`amperite/sm86/tools/convert/mistral5_gguf_pack.py` supports two GGUF formats ([gguf-pack](../../amperite/docs/mistral5/gguf-pack.md)):

- `mistral5` (e.g. MC-MXFP4-Q8_0): native GGML MXFP4 experts are repacked bit-losslessly to planar MXFP4 (no
  dequant/requant); Q8_0 dense matrices, head, embedding, and MTP weights are carried directly as Q8_0; F32 norms, gates,
  convs, and wide-residual logits are BF16-exact and carried directly; `router_biases` stays F32.
- `nemochonk` (llama.cpp K-quant): dense weights are dequantised to BF16, experts are requantised to MXFP4 (relative RMSE
  ~0.07), and wide-residual/`A_log` transforms are inverted. No MTP section.

## Quality gate

Not yet scored with `basalt-bench --kld` against a BF16/release reference. `--kv int8` against `--kv bf16` is not yet
scored either; its kernel error against the bf16 cache is checked in `kernels_parity.cpp` (`sparse_mqa_int8 vs bf16`). Greedy decode parity between `--spec 0`,
`--spec 2`, and `--spec 4` and batched prefill coherence have been verified on the packed MC-MXFP4-Q8_0 model on RTX 3090.
