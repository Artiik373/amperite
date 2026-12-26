# Mistral 5 Nano: kernels

All GPU kernels are in `amperite/sm86/models/mistral5/kernels/`, declared in `amperite/sm86/include/basalt/models/mistral5/kernels.hpp`.
The AVX2+FMA CPU expert pool is in `amperite/sm86/models/mistral5/cpu_experts.cpp` (`cpu_experts.hpp`), with its
AVX-VNNI W2 dot in `cpu_experts_vnni.cpp` (`cpu_experts_vnni.hpp`). Activations are fp32 on the device. Every kernel takes `void* stream` (null = synchronise). CPU references with the
same rounding points are in `reference.hpp`; shared scalars (bf16, E4M3, UE8M0, E2M1) are in `numerics.hpp`.

Reused, not new: `router_bf16` / `router` (Sigmoid gate, k 10, 512 experts, `weight_scale` 3.16; shared xreg prompt path
processes up to 8 tokens per block, bit-exact to the 4-token path), `rms_norm_rows`,
`bf16_gemv` for BF16 decode, `iq_mmvq` for raw native dense decode (Q8_1 activations), `prefill::mmq` for raw native
dense prompts, and `native_q8_planes_mmvq` / `prefill::q8::gemm` for Q8_0 decode and prefill.

## Kernels (sm_86)

| Kernel | File | Shapes | Implementation |
|---|---|---|---|
| `wide_broadcast` | wide_residual.cu | x `[T,3072]` to `[T,3,3072]` | Vectorized `float4` broadcast across 3 streams. |
| `wide_write_read` | wide_residual.cu | `[T,3,3072]`, update `[T,3072]` | Register-resident `float4` fast path for `H=3072` (zero smem for mix) with hardware `cvt.rn.bf16x2.f32`; optional `r2.norm_w == nullptr` writes un-normed wide readout for MTP. |
| `wide_broadcast_b16`, `wide_write_read_b16` | wide_residual.cu | bf16 `[T,3,3072]` streams | Prompt-part stream storage: same bits as the float path, half the bytes (`uint2` loads/stores); `wide_broadcast_b16` writes bf16 stream values. |
| `clamped_relu2` | wide_residual.cu | any `n` | Vectorized `float4` `relu(16*tanh(x/16))^2`. |
| `gdp_conv` | gdp.cu | `[T,16896]`, weight `[16896,4]` | Depthwise causal conv width 4 + SiLU, updates history after `n_keep`. |
| `gdp_recur` | gdp.cu | 24 heads, k 128, v 64, 3 updates | Coalesced `float4` state. Single-launch fused kernel for `T <= 8`; `BV=8` V-tiled (`192` blocks) + per-head RMSNorm for `T > 8`, bitwise identical reduction order. |
| `index_q_prep` | indexer.cu | q `[T,4,128]`, w `[T,4]` | E4M3 quantisation of q with power-of-two scale folded into head weights. |
| `index_k_write` | indexer.cu | k `[T,128]` | LayerNorm (eps 1e-6), E4M3 quantisation to key cache. |
| `index_topk` | indexer.cu | cache of N keys, topk 2048 | Coalesced `uint4` loads + FP16 TC `mma.m16n8k16`, exact finite E4M3x2->FP16x2 bit-field conversion; radix select with `float4` loads, `__match_any_sync` histogram, an 8192-key shared candidate list once the prefix bucket fits, warp-scan compaction with four positions/thread, and early exit. Decode contexts from 65536 positions with at most 16 token rows use a threshold kernel plus stream-ordered multi-block count and fill (64 blocks, scratch API `index_topk_scratch_bytes`); smaller contexts, extra rows or null scratch keep the single-block selector, with identical chosen positions. |
| `sparse_mqa` | attention.cu | 16 q heads, 1 KV head, dim 256 | 32 fixed splits, 8 warps/block, BF16 TC `mma.m16n8k16` (`ldmatrix`) for `Q*K^T`, full fp32 `P*V`, online softmax + merge. |
| `sparse_mqa_int8` | attention.cu | as `sparse_mqa`, int8 K/V + fp16 scale per 64 | Same kernel: K codes widened to BF16 while the tile is staged, V codes kept int8 in smem and widened to fp32 in `P*V`. |
| `kv_store_int8` | glue.cu | k, v `[T,256]` | One warp per 64 channels: bf16 round, amax, fp16 scale, `rint` codes. |
| `bf16_linear` / `bf16_linear_strided` | linear.cu | x `[T,K]` fp32, w `[N,K]` BF16 | `128x128x32` 2-stage double-buffered `cp.async.cg` + `ldmatrix` + BF16 TC `mma.m16n8k16`; the strided form writes row t at `y + t * ldy` for a segment of a joined dense output. |
| `experts_groups` | experts.cu | 512 experts, 768->4096->768, MXFP4 | 3-stage `cp.async.cg` + FP16 TC `mma.m16n8k16` (128 K/stage, coalesced 4B scale loads, 2-way ILP); `experts_groups_wide` (32 pairs/group, pre-converted fp16 `x16`, bf16 `y16`) serves prompt parts; `experts_combine_bf16` / `experts_combine_hybrid_bf16_map` combine GPU slots with compact per-token CPU partial sums. |
| `experts_weight_bf16` | experts.cu | native-IQ expert outputs `[npairs, 768]` | applies router weights and BF16 rounding in place for pairs whose GPU mask is set, before the existing combine kernels. |
| `experts_weight_bf16_scatter` | experts.cu | compact native part outputs `[entries, 768]` + pair ids | weights and BF16-rounds each compact entry into its pair row of the wide bf16 prompt workspace. |
| shared native IQ experts | kernels/iq_kernels | 768->4096->768 gateless, type per block | `native_expert_grouped` (GPU) and `native_gu_rows` / `native_down_rows` (CPU) on raw GGUF slices with `relu2_cap = 16`; `NativeExpertLayout` and `NativeFmt` come from `basalt/kernels/iq_kernels.hpp` / `cpu/native_expert.hpp`. The IQ sub8 path (types 16/17/18/19/21/22/29, n_embd 768, n_ff 4096) stages each batch's q8_1 activations in shared memory as 48-byte aligned slots (`2x LDS.128 + LDS.32` instead of 8 scalar global loads), stages the i-codebook tables once per block, fuses up + squared-clamped-ReLU + q8_1 in one kernel, and tiles down K=128 in double-buffered 32-block shared tiles; both dispatch exact column counts 1..6 and keep the generic path's bitwise sums. When a call averages at least 16 entries per group (`cap_entries >= 16 * cap_groups`) a wide pass takes 8 entries per weight decode in both up and down kernels; it is bitwise identical to the narrow pass (G=24 T=1..32). `Split` weight loads use aligned funnel loads and `prmt.b32` sign masks. `native_expert_fused_scratch_bytes` gives the fused path's q8_1-only scratch; the generic fallback still uses `native_expert_scratch_bytes`. |
| shared native dense | kernels/iq_kernels, native_mmvq, prefill/mmq | raw IQ/K/Q8_0/BF16 segments | `iq_mmvq` (and `native_mmvq` for Q6_K) on Q8_1 activations for decode windows and `prefill::mmq::Context` products for prompts; BF16 slices use `bf16_linear_strided`; output rows are strided into joined part destinations. |
| `gather_rows_flat` | glue.cu | rows `[M][width]` | Device gather of compact CPU token rows for the prompt-part CPU expert path. |
| `gather_rows_bytes` | glue.cu | byte rows `[M][stride]` -> `[N][row_bytes]` | Device row gather for the compact draft head (Q8_0 codes/scales, native-IQ raw rows, BF16 rows), with aligned 32-bit copies when possible. |
| `pick_prob_d2h_signal` | glue.cu | vocab logits + greedy pick | One-block softmax probability of the MTP draft pick, copied to mapped host memory with the pick flag (draft-policy confidence). |
| `pick_prob_map_d2h_signal` | glue.cu | draft-subset logits + row-to-token map | One-block argmax and subset softmax probability, maps the picked row to its real token id and publishes both to mapped host memory with the flag. |
| `CpuExpertPool` | cpu_experts.cpp, cpu_experts_vnni.cpp | planar MXFP4 blobs in host RAM | AVX2+FMA `_mm_shuffle_epi8` LUT, 2-row unrolled `NT=1` and 2-row x 2-token activation-sharing `NT=2` paths, ReLU<=0 `tanh` skip, lock-free 16-slot epoch-ring thread pool; prompt parts pass compact token sets (`n_tokens = M`, `tok` remapped). On AVX-VNNI CPUs jobs with `n <= 2` run the W2 dot through int16 per-4-channel-lane activations and `_mm256_dpwssd_avx_epi32` (two weight rows at once); W1 and `n >= 3` stay the exact AVX2 path. |

## Parity tests & microbenches

- `amperite/tests/models/mistral5/kernels_parity.cpp`: parity + window invariance + microbenches on real geometry
  (including `pick_prob_map_d2h_signal`, `gather_rows_bytes`, and multi-block `index_topk` ties/varied matches at
  ctx 65536 and 131072 with both selectors).
- `amperite/tests/models/mistral5/cpu_experts_test.cpp`: parity against `ref::expert_one` + 24-blob (`~80 MB`) bandwidth
  bench (prints `cpu_experts_vnni: on|off`; checks the VNNI path on supporting CPUs at `T=1/2` and the exact AVX2 path
  at `T=4`, tolerance `3e-2`).
- `amperite/tests/models/mistral5/geometry_test.cpp`: block plan, tensor names, and blob size (`3,342,336` B).
- `amperite/tests/models/mistral5/iq_test.cpp`: `experts_weight_bf16`, `experts_weight_bf16_scatter`, `bf16_linear_strided`, native dense decode
  (`iq_mmvq`, Q6_K via `native_mmvq`) and prompt (MMQ with strided destination and guards) for types IQ1_S/IQ1_M/IQ2_S/
  IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/Q8_0/Q6_K against a double reference over ggml-dequantised rows, every unique
  `(up_type, down_type)` pair in a native-IQ pack (CPU and GPU; a pack path argument enables the pack cases), and the
  experts microbench (`G=24`, `T=1/2/4/8/16/32`) with the sub8 A/B toggle (bitwise equal to the generic path).
- `amperite/tests/models/mistral5/compact_memory_test.cpp`: `slot_plan.hpp` alignment, greedy budget filling,
  skipping oversized candidates, profile/fallback interleaving order, and the native pack's 29 block sizes without
  uniform MTP-stride padding.
