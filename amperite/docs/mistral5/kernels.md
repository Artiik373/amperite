# Mistral 5 Nano: kernels

All kernels are in `amperite/sm86/models/mistral5/kernels/`, declared in `amperite/sm86/include/basalt/models/mistral5/kernels.hpp`.
Activations are fp32 on the device. Every kernel takes `void* stream` (null = synchronise). CPU references with the
same rounding points are in `reference.hpp`; shared scalars (bf16, E4M3, UE8M0, E2M1) are in `numerics.hpp`.

Reused, not new: `router_bf16` (Sigmoid gate, k 10, 512 experts, `weight_scale` 3.16), `layernorm_affine_rows`
(indexer LayerNorm), `rms_norm_rows`, `bf16_gemv`/GEMM for every projection.

## New kernels

| Kernel | File | Shapes | What it does |
|---|---|---|---|
| `wide_broadcast` | wide_residual.cu | x `[T,3072]` to streams `[T,3,3072]` | Repeats the embedding into 3 streams. |
| `wide_write_read` | wide_residual.cu | streams `[T,3,3072]`, update `[T,3072]` | Writes `x_s = bf16(u*2*sig(w_s) + x_s*(1-0.1*sig(-t_s)))` in place, then 1 or 2 reads `rmsnorm(bf16(sum bf16(sig(r_s))*x_s))*w` (eps 1e-5). Two reads are for the MoE shortcut. |
| `clamped_relu2` | wide_residual.cu | any `n` | `relu(16*tanh(x/16))^2 * scale`; `round_mid` picks the bf16 rounding point. |
| `gdp_conv` | gdp.cu | `[T,16896]`, weight `[16896,4]`, history `[3,16896]` | Depthwise causal conv width 4 and SiLU over q, k, v. Writes the new history after `n_keep` tokens (may alias the input history). |
| `gdp_recur` | gdp.cu | 24 heads, k 128, v 64, 3 updates, state `[24,64,128]` fp32 | Decay, beta, q/k L2 norm, 3 Householder delta updates a token, gated RMS norm per head, state after `n_keep` tokens. A block a head; sequential over tokens. |
| `index_q_prep` | indexer.cu | q `[T,4,128]`, w `[T,4]` | E4M3 quantisation of q with a power-of-two scale; folds the scale and `128^-0.5 * 4^-0.5` into the head weights. |
| `index_k_write` | indexer.cu | k `[T,128]` | LayerNorm (eps 1e-6), E4M3 quantisation, writes code and scale to the key cache. |
| `index_topk` | indexer.cu | cache of N keys, topk 2048 | Logits `sum_h w_h*relu(q8.k8)*kscale`, radix select, ascending ids. With N <= topk the list is the identity. |
| `sparse_mqa` | attention.cu | 16 q heads, 1 KV head, dim 256, NoPE, scale 1/16 | Attention over the selected ids: 16 fixed splits of the list, a lane a key per tile of 32 rows, online softmax, then a merge. Needs `sparse_mqa_ws_floats` of workspace. |
| `bf16_linear` | linear.cu | x `[T,K]` fp32, w `[N,K]` BF16 | Prompt-path linear on the tensor cores (mma m16n8k16, fp32 accumulate), x rounded to bf16, y optionally rounded. Decode of one token uses `bf16_gemv`. |
| `experts_plan` | experts.cu | ids `[T,10]` | Groups (token, slot) pairs by expert, up to 8 pairs a group. |
| `experts_forward` | experts.cu | 512 experts, 768 to 4096 to 768, MXFP4 | Non-gated expert MLP on MXFP4 blobs: up, clamped relu2, square, down, weighted slot sum. Blob layout in [pack](pack.md). |

Rounding points of the expert kernel: w1 product to bf16, clamped value to bf16, square to bf16, w2 product times the
router weight to bf16 per pair, then the slot sum. The dense FFN uses end rounding (`round_mid` false).

## Parity tests

`amperite/tests/models/mistral5/kernels_parity.cpp` (GPU, skips with 77 without a device) at the real geometry:

- wide residual: write and 1/2 reads against `ref::wide_write_read`, T in {1, 6}.
- `clamped_relu2` against `ref::clamped_relu2`, both rounding points.
- GDP conv and recurrence against `ref::gdp_conv`/`ref::gdp_recur`; window invariance: one pass of T tokens equals passes of
  1 token and of 2+4 tokens, bit for bit (state and output).
- indexer: codes bit-equal, scales within a differing fraction of 2e-3, top-k set equal; N <= 2048 gives the identity.
- sparse MQA against `ref::sparse_mqa`; window invariance.
- `bf16_linear` against `ref::bf16_linear` (T 70, N 1000: not tile multiples); one-row invariance.
- experts: against `ref::expert_one` for random blobs; invariance of one token's output to the other tokens in the batch.

`amperite/tests/models/mistral5/geometry_test.cpp` (CPU): the block plan of the real pattern (40 blocks, 32 GDP, 8 attention,
28 MoE, 4 dense, 8 without FFN), the layer numbers, an error on a bad pattern, blob size 3342336.

## Microbench lines

The parity binary prints `bench <name> us GB/s` for: the wide residual write and read, `clamped_relu2 16x4096`,
`gdp_conv T=1`, `gdp_recur T=1` and `T=256`, `index_topk ctx=32768 T=1`, `sparse_mqa T=1 topk=2048`, `experts_forward`
at several token counts, and `bf16_linear T=512 3072->9216`.
